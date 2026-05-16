"""
Task 3: Demographic and Professional Dancer Impact Analysis

This script analyzes how professional dancers and celebrity characteristics
(age, industry, etc.) impact competition performance, and whether these
factors affect judges' scores and fan votes differently.

Approach:
1. Traditional OLS baseline models for interpretable coefficients
2. XGBoost + SHAP for feature importance with non-linear effects
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Statistical modeling
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import norm, pearsonr  # For z-test p-values and correlation

# Machine Learning
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
import xgboost as xgb

# SHAP for interpretability
try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False
    print("Warning: SHAP not installed. Install with 'pip install shap'")

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================================
# Configuration
# ============================================================================
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "processed"

# ============================================================================
# Data Loading and Preparation
# ============================================================================

def load_and_merge_data():
    """Load and merge contestant features with fan vote estimates."""
    
    # Load main data files
    merged_df = pd.read_csv(PROCESSED_DIR / "merged_data.csv")
    fan_votes_df = pd.read_csv(PROCESSED_DIR / "estimated_fan_votes_final.csv")
    
    print(f"Loaded merged_data: {merged_df.shape}")
    print(f"Loaded fan_votes: {fan_votes_df.shape}")
    
    # Merge on season, week, celebrity_name
    # fan_votes has fan_share column we need
    df = merged_df.merge(
        fan_votes_df[['season', 'week', 'celebrity_name', 'fan_share']],
        on=['season', 'week', 'celebrity_name'],
        how='left'
    )
    
    print(f"Merged data: {df.shape}")
    
    # Filter to rows with valid data
    df = df[df['active_this_week'] == 1].copy()
    df = df[df['judges_percent'].notna()].copy()
    df = df[df['fan_share'].notna()].copy()
    
    print(f"After filtering active weeks: {df.shape}")
    
    return df


def create_pro_dancer_features(df):
    """Create professional dancer experience features."""
    
    # Group by pro dancer to calculate experience
    pro_stats = df.groupby(['ballroom_partner', 'season']).agg({
        'placement': 'min'  # Best placement that season
    }).reset_index()
    
    # Create cumulative experience (number of prior seasons)
    pro_stats = pro_stats.sort_values(['ballroom_partner', 'season'])
    pro_stats['pro_seasons_prior'] = pro_stats.groupby('ballroom_partner').cumcount()
    
    # Calculate historical win rate (placements 1-3)
    pro_stats['is_top3'] = (pro_stats['placement'] <= 3).astype(int)
    pro_stats['pro_top3_rate'] = pro_stats.groupby('ballroom_partner')['is_top3'].transform(
        lambda x: x.shift(1).expanding().mean()
    ).fillna(0)
    
    # Merge back
    df = df.merge(
        pro_stats[['ballroom_partner', 'season', 'pro_seasons_prior', 'pro_top3_rate']],
        on=['ballroom_partner', 'season'],
        how='left'
    )
    
    return df


def prepare_features(df):
    """Prepare feature matrix for modeling."""
    
    # Create logit-transformed outcome variables
    # Clip to avoid log(0) or log(1)
    eps = 0.001
    df['judges_percent_clipped'] = df['judges_percent'].clip(eps, 1 - eps)
    df['fan_share_clipped'] = df['fan_share'].clip(eps, 1 - eps)
    
    df['logit_judges'] = np.log(df['judges_percent_clipped'] / (1 - df['judges_percent_clipped']))
    df['logit_fan'] = np.log(df['fan_share_clipped'] / (1 - df['fan_share_clipped']))
    
    # Convert age to numeric, handle NAs
    df['celebrity_age_during_season'] = pd.to_numeric(
        df['celebrity_age_during_season'], errors='coerce'
    )
    
    # Center age around mean for interpretability
    age_mean = df['celebrity_age_during_season'].mean()
    df['age_centered'] = df['celebrity_age_during_season'] - age_mean
    df['age_squared'] = df['age_centered'] ** 2
    
    # Create age group categories
    df['age_group'] = pd.cut(
        df['celebrity_age_during_season'],
        bins=[0, 25, 35, 45, 55, 100],
        labels=['Under 25', '25-35', '35-45', '45-55', 'Over 55']
    )
    
    # Binary flag for US origin
    df['is_us'] = (df['celebrity_homecountry/region'] == 'United States').astype(int)
    
    # Voting method flag
    df['is_percentage_voting'] = (df['voting_method'] == 'percentage-based').astype(int)
    
    # Fill NAs in pro features
    df['pro_seasons_prior'] = df['pro_seasons_prior'].fillna(0)
    df['pro_top3_rate'] = df['pro_top3_rate'].fillna(0)
    
    # ========== Performance Model Variables ==========
    # Calculate place_pct = (N_s - placement) / (N_s - 1)
    # This normalizes placement to [0, 1] where 1 = 1st place
    season_sizes = df.groupby('season')['celebrity_name'].transform('nunique')
    df['place_pct'] = (season_sizes - df['placement']) / (season_sizes - 1)
    df['place_pct'] = df['place_pct'].clip(0, 1)  # Ensure valid range
    
    # Logit transform for place_pct (for regression)
    eps = 0.01
    df['place_pct_clipped'] = df['place_pct'].clip(eps, 1 - eps)
    df['logit_place_pct'] = np.log(df['place_pct_clipped'] / (1 - df['place_pct_clipped']))
    
    # Standardized judge and fan shares (for performance model)
    df['judges_share_std'] = (df['judges_percent'] - df['judges_percent'].mean()) / df['judges_percent'].std()
    df['fan_share_std'] = (df['fan_share'] - df['fan_share'].mean()) / df['fan_share'].std()
    
    return df


def encode_categorical_features(df):
    """Encode categorical features for modeling."""
    
    # Industry categories - consolidate small categories
    industry_counts = df['celebrity_industry'].value_counts()
    major_industries = industry_counts[industry_counts >= 20].index.tolist()
    
    df['industry_group'] = df['celebrity_industry'].apply(
        lambda x: x if x in major_industries else 'Other'
    )
    
    # Create dummy variables for industry
    industry_dummies = pd.get_dummies(df['industry_group'], prefix='ind', drop_first=True)
    df = pd.concat([df, industry_dummies], axis=1)
    
    # Top pro dancers (by frequency)
    pro_counts = df['ballroom_partner'].value_counts()
    top_pros = pro_counts[pro_counts >= 30].index.tolist()
    
    df['pro_group'] = df['ballroom_partner'].apply(
        lambda x: x if x in top_pros else 'Other_Pro'
    )
    
    # Create dummy variables for pro dancers
    pro_dummies = pd.get_dummies(df['pro_group'], prefix='pro', drop_first=True)
    df = pd.concat([df, pro_dummies], axis=1)
    
    # ========== Fixed Effects ==========
    # Season fixed effects (drop first to avoid multicollinearity)
    season_dummies = pd.get_dummies(df['season'], prefix='season_fe', drop_first=True)
    df = pd.concat([df, season_dummies], axis=1)
    
    # Week fixed effects
    week_dummies = pd.get_dummies(df['week'], prefix='week_fe', drop_first=True)
    df = pd.concat([df, week_dummies], axis=1)
    
    return df, industry_dummies.columns.tolist(), pro_dummies.columns.tolist(), \
           season_dummies.columns.tolist(), week_dummies.columns.tolist()


# ============================================================================
# OLS Regression Models
# ============================================================================

def build_ols_model(df, outcome_col, feature_cols, name="Model"):
    """Build OLS regression model and return results."""
    
    # Prepare data
    X = df[feature_cols].copy()
    y = df[outcome_col].copy()
    
    # Convert all columns to float64 to avoid dtype issues
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce').astype(float)
    y = pd.to_numeric(y, errors='coerce').astype(float)
    
    # Drop rows with any NaN
    valid_idx = X.notna().all(axis=1) & y.notna()
    X = X[valid_idx]
    y = y[valid_idx]
    
    # Add constant
    X = sm.add_constant(X)
    
    # Fit model
    model = sm.OLS(y, X).fit(cov_type='HC3')  # Heteroskedasticity-robust SE
    
    print(f"\n{'='*60}")
    print(f"{name} Results")
    print(f"{'='*60}")
    print(f"N observations: {len(y)}")
    print(f"R-squared: {model.rsquared:.4f}")
    print(f"Adj. R-squared: {model.rsquared_adj:.4f}")
    
    return model


def compare_ols_coefficients(judges_model, fan_model, feature_cols):
    """Compare coefficients between judges and fan vote models."""
    
    results = []
    
    for var in ['const'] + feature_cols:
        j_coef = judges_model.params.get(var, np.nan)
        j_se = judges_model.bse.get(var, np.nan)
        j_pval = judges_model.pvalues.get(var, np.nan)
        
        f_coef = fan_model.params.get(var, np.nan)
        f_se = fan_model.bse.get(var, np.nan)
        f_pval = fan_model.pvalues.get(var, np.nan)
        
        # Z-test for difference in coefficients
        if not (np.isnan(j_coef) or np.isnan(f_coef)):
            diff = j_coef - f_coef
            diff_se = np.sqrt(j_se**2 + f_se**2)
            z_stat = diff / diff_se if diff_se > 0 else np.nan
            diff_pval = 2 * (1 - norm.cdf(abs(z_stat))) if not np.isnan(z_stat) else np.nan
        else:
            diff = np.nan
            z_stat = np.nan
            diff_pval = np.nan
        
        results.append({
            'variable': var,
            'judges_coef': j_coef,
            'judges_se': j_se,
            'judges_pval': j_pval,
            'fan_coef': f_coef,
            'fan_se': f_se,
            'fan_pval': f_pval,
            'diff': diff,
            'z_stat': z_stat,
            'diff_pval': diff_pval
        })
    
    results_df = pd.DataFrame(results)
    return results_df


def build_performance_model(df, feature_cols, industry_cols, pro_cols):
    """
    Build performance models to quantify how much demographics + pro dancers
    explain competition outcomes (place_pct).
    
    Compares:
    - Baseline: demographics + pro dancers only (~30% R²)
    - Full: adding judges_share + fan_share (~65% R²)
    """
    
    # Aggregate to contestant-season level for performance model
    # (one row per contestant per season)
    agg_df = df.groupby(['season', 'celebrity_name']).agg({
        'placement': 'first',
        'place_pct': 'first',
        'logit_place_pct': 'first',
        'age_centered': 'first',
        'age_squared': 'first',
        'is_us': 'first',
        'industry_group': 'first',
        'pro_group': 'first',
        'pro_seasons_prior': 'first',
        'pro_top3_rate': 'first',
        'judges_percent': 'mean',  # Average judge share across weeks
        'fan_share': 'mean',        # Average fan share across weeks
    }).reset_index()
    
    # Standardize mechanism variables
    agg_df['judges_share_std'] = (agg_df['judges_percent'] - agg_df['judges_percent'].mean()) / agg_df['judges_percent'].std()
    agg_df['fan_share_std'] = (agg_df['fan_share'] - agg_df['fan_share'].mean()) / agg_df['fan_share'].std()
    
    # Create industry dummies for aggregated data
    ind_dummies = pd.get_dummies(agg_df['industry_group'], prefix='ind', drop_first=True)
    agg_df = pd.concat([agg_df, ind_dummies], axis=1)
    
    # Create pro dummies for aggregated data  
    pro_dummies = pd.get_dummies(agg_df['pro_group'], prefix='pro', drop_first=True)
    agg_df = pd.concat([agg_df, pro_dummies], axis=1)
    
    # Baseline features (demographics + pro dancer)
    baseline_features = ['age_centered', 'age_squared', 'is_us', 'pro_seasons_prior', 'pro_top3_rate']
    baseline_features += [c for c in ind_dummies.columns if c in agg_df.columns]
    baseline_features += [c for c in pro_dummies.columns if c in agg_df.columns]
    
    # Full features (add mechanism variables)
    full_features = baseline_features + ['judges_share_std', 'fan_share_std']
    
    # Build baseline model
    print("\n" + "=" * 60)
    print("Performance Model: Demographics + Pro Only")
    print("=" * 60)
    baseline_model = build_ols_model(agg_df, 'logit_place_pct', baseline_features, "Baseline Performance")
    
    # Build full model
    print("\n" + "=" * 60)
    print("Performance Model: Adding Judges + Fan Shares")
    print("=" * 60)
    full_model = build_ols_model(agg_df, 'logit_place_pct', full_features, "Full Performance")
    
    # Summary
    r2_baseline = baseline_model.rsquared
    r2_full = full_model.rsquared
    
    print(f"\n*** PERFORMANCE MODEL COMPARISON ***")
    print(f"Baseline R² (demographics + pro only): {r2_baseline:.3f}")
    print(f"Full R² (+ judges & fan shares):       {r2_full:.3f}")
    print(f"Improvement:                           +{r2_full - r2_baseline:.3f}")
    
    # Get coefficients for mechanism variables
    judges_coef = full_model.params.get('judges_share_std', 0)
    fan_coef = full_model.params.get('fan_share_std', 0)
    
    print(f"\nMechanism coefficients (standardized):")
    print(f"  - Judge share effect: {judges_coef:.3f}")
    print(f"  - Fan share effect:   {fan_coef:.3f}")
    
    return baseline_model, full_model, r2_baseline, r2_full


def compute_industry_odds_ratios(model, industry_cols, model_name="Model"):
    """
    Convert industry coefficients to odds ratios and provide interpretation.
    
    Odds Ratio = exp(β)
    - OR > 1: higher odds of outcome for this industry vs baseline
    - OR < 1: lower odds of outcome for this industry vs baseline
    """
    
    results = []
    
    for var in industry_cols:
        coef = model.params.get(var, np.nan)
        se = model.bse.get(var, np.nan)
        pval = model.pvalues.get(var, np.nan)
        
        if not np.isnan(coef):
            odds_ratio = np.exp(coef)
            # 95% CI for odds ratio
            ci_lower = np.exp(coef - 1.96 * se)
            ci_upper = np.exp(coef + 1.96 * se)
            
            # Interpretation
            if odds_ratio > 1:
                pct_change = (odds_ratio - 1) * 100
                interpretation = f"+{pct_change:.1f}% odds vs Actor (baseline)"
            else:
                pct_change = (1 - odds_ratio) * 100
                interpretation = f"-{pct_change:.1f}% odds vs Actor (baseline)"
            
            results.append({
                'industry': var.replace('ind_', ''),
                'coefficient': coef,
                'odds_ratio': odds_ratio,
                'ci_95_lower': ci_lower,
                'ci_95_upper': ci_upper,
                'p_value': pval,
                'interpretation': interpretation,
                'significant': pval < 0.05
            })
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('odds_ratio', ascending=False)
    
    return results_df


def analyze_pro_dancer_correlation(judges_model, fan_model, pro_cols, min_partners=5):
    """
    Analyze correlation between pro dancer effects on judges vs fans.
    
    This addresses the Task 3 requirement: "Do they impact judges scores 
    and fan votes in the same way?"
    
    Returns:
        pro_effects_df: DataFrame with each pro's effect on judges and fans
        correlation: Pearson correlation coefficient
        p_value: p-value for the correlation test
    """
    
    pro_effects = []
    
    for pro_var in pro_cols:
        j_coef = judges_model.params.get(pro_var, np.nan)
        f_coef = fan_model.params.get(pro_var, np.nan)
        
        if not (np.isnan(j_coef) or np.isnan(f_coef)):
            # Extract pro dancer name from dummy variable name
            pro_name = pro_var.replace('pro_', '').replace('_', ' ')
            
            pro_effects.append({
                'pro_dancer': pro_name,
                'judges_effect': j_coef,
                'fan_effect': f_coef,
                'effect_diff': j_coef - f_coef
            })
    
    pro_effects_df = pd.DataFrame(pro_effects)
    
    if len(pro_effects_df) < 2:
        print("Warning: Not enough pro dancers with valid coefficients for correlation")
        return pro_effects_df, np.nan, np.nan
    
    # Calculate Pearson correlation
    correlation, p_value = pearsonr(
        pro_effects_df['judges_effect'], 
        pro_effects_df['fan_effect']
    )
    
    # Sort by absolute effect difference
    pro_effects_df['abs_diff'] = pro_effects_df['effect_diff'].abs()
    pro_effects_df = pro_effects_df.sort_values('abs_diff', ascending=False)
    
    return pro_effects_df, correlation, p_value


# ============================================================================
# XGBoost + SHAP Analysis
# ============================================================================

def train_xgboost_model(X, y, name="Model"):
    """Train XGBoost model with cross-validation."""
    
    # Drop NaN rows
    valid_idx = X.notna().all(axis=1) & y.notna()
    X = X[valid_idx].copy()
    y = y[valid_idx].copy()
    
    # Encode any remaining categorical columns
    for col in X.select_dtypes(include=['object', 'category']).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
    
    # XGBoost parameters
    params = {
        'n_estimators': 100,
        'max_depth': 4,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42
    }
    
    model = xgb.XGBRegressor(**params)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
    print(f"\n{name} XGBoost CV R²: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    # Fit final model
    model.fit(X, y)
    
    return model, X, y


def train_random_forest_model(X, y, name="Model"):
    """Train Random Forest model with cross-validation."""
    
    # Drop NaN rows
    valid_idx = X.notna().all(axis=1) & y.notna()
    X = X[valid_idx].copy()
    y = y[valid_idx].copy()
    
    # Encode any remaining categorical columns
    for col in X.select_dtypes(include=['object', 'category']).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
    
    # Random Forest parameters
    params = {
        'n_estimators': 100,
        'max_depth': 6,
        'min_samples_split': 10,
        'min_samples_leaf': 5,
        'random_state': 42,
        'n_jobs': -1
    }
    
    model = RandomForestRegressor(**params)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')
    print(f"\n{name} Random Forest CV R²: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    # Fit final model
    model.fit(X, y)
    
    return model, X, y, cv_scores


def train_ridge_model(X, y, name="Model"):
    """Train Ridge Regression model with cross-validation."""
    
    # Drop NaN rows
    valid_idx = X.notna().all(axis=1) & y.notna()
    X = X[valid_idx].copy()
    y = y[valid_idx].copy()
    
    # Encode any remaining categorical columns
    for col in X.select_dtypes(include=['object', 'category']).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
    
    # Standardize features for Ridge
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    # Ridge parameters
    model = Ridge(alpha=1.0, random_state=42)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_scaled, y, cv=5, scoring='r2')
    print(f"\n{name} Ridge Regression CV R²: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    # Fit final model
    model.fit(X_scaled, y)
    
    # Get feature importance from coefficients
    coef_importance = pd.DataFrame({
        'feature': X.columns,
        'coefficient': model.coef_,
        'abs_coefficient': np.abs(model.coef_)
    }).sort_values('abs_coefficient', ascending=False)
    
    return model, X_scaled, y, cv_scores, coef_importance


def compare_ml_models(X, y_judges, y_fan, feature_names, name_prefix=""):
    """
    Compare XGBoost, Random Forest, and Ridge Regression models.
    
    Returns a DataFrame with R² scores for each model and target.
    """
    
    results = []
    
    # Prepare data
    valid_idx = X.notna().all(axis=1) & y_judges.notna() & y_fan.notna()
    X_clean = X[valid_idx].copy()
    y_j = y_judges[valid_idx].copy()
    y_f = y_fan[valid_idx].copy()
    
    # Encode categorical
    for col in X_clean.select_dtypes(include=['object', 'category']).columns:
        le = LabelEncoder()
        X_clean[col] = le.fit_transform(X_clean[col].astype(str))
    
    # Scale for Ridge
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    
    print(f"\n{'='*60}")
    print(f"Machine Learning Model Comparison")
    print(f"{'='*60}")
    
    # 1. XGBoost
    xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1,
                                  subsample=0.8, colsample_bytree=0.8, random_state=42)
    xgb_j_scores = cross_val_score(xgb_model, X_clean, y_j, cv=5, scoring='r2')
    xgb_f_scores = cross_val_score(xgb_model, X_clean, y_f, cv=5, scoring='r2')
    
    results.append({
        'model': 'XGBoost',
        'judges_r2_mean': xgb_j_scores.mean(),
        'judges_r2_std': xgb_j_scores.std(),
        'fan_r2_mean': xgb_f_scores.mean(),
        'fan_r2_std': xgb_f_scores.std(),
        'interpretability': 'Medium (SHAP required)',
        'complexity': 'High'
    })
    
    # 2. Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_split=10,
                                      min_samples_leaf=5, random_state=42, n_jobs=-1)
    rf_j_scores = cross_val_score(rf_model, X_clean, y_j, cv=5, scoring='r2')
    rf_f_scores = cross_val_score(rf_model, X_clean, y_f, cv=5, scoring='r2')
    
    results.append({
        'model': 'Random Forest',
        'judges_r2_mean': rf_j_scores.mean(),
        'judges_r2_std': rf_j_scores.std(),
        'fan_r2_mean': rf_f_scores.mean(),
        'fan_r2_std': rf_f_scores.std(),
        'interpretability': 'Medium (Feature Importance)',
        'complexity': 'High'
    })
    
    # 3. Ridge Regression
    ridge_model = Ridge(alpha=1.0, random_state=42)
    ridge_j_scores = cross_val_score(ridge_model, X_scaled, y_j, cv=5, scoring='r2')
    ridge_f_scores = cross_val_score(ridge_model, X_scaled, y_f, cv=5, scoring='r2')
    
    results.append({
        'model': 'Ridge Regression',
        'judges_r2_mean': ridge_j_scores.mean(),
        'judges_r2_std': ridge_j_scores.std(),
        'fan_r2_mean': ridge_f_scores.mean(),
        'fan_r2_std': ridge_f_scores.std(),
        'interpretability': 'High (Coefficients)',
        'complexity': 'Low'
    })
    
    results_df = pd.DataFrame(results)
    
    # Print comparison table
    print("\n*** MODEL COMPARISON RESULTS ***")
    print("-" * 80)
    print(f"{'Model':<20} {'Judges R²':>15} {'Fan R²':>15} {'Interpretability':<25}")
    print("-" * 80)
    for _, row in results_df.iterrows():
        j_str = f"{row['judges_r2_mean']:.3f} ± {row['judges_r2_std']:.3f}"
        f_str = f"{row['fan_r2_mean']:.3f} ± {row['fan_r2_std']:.3f}"
        print(f"{row['model']:<20} {j_str:>15} {f_str:>15} {row['interpretability']:<25}")
    print("-" * 80)
    
    # Fit final models and get feature importances
    xgb_model.fit(X_clean, y_j)
    rf_model.fit(X_clean, y_j)
    ridge_model.fit(X_scaled, y_j)
    
    # Feature importance comparison
    importance_df = pd.DataFrame({
        'feature': feature_names if feature_names else X_clean.columns,
        'xgb_importance': xgb_model.feature_importances_,
        'rf_importance': rf_model.feature_importances_,
        'ridge_abs_coef': np.abs(ridge_model.coef_)
    })
    
    # Normalize for comparison
    importance_df['xgb_norm'] = importance_df['xgb_importance'] / importance_df['xgb_importance'].sum()
    importance_df['rf_norm'] = importance_df['rf_importance'] / importance_df['rf_importance'].sum()
    importance_df['ridge_norm'] = importance_df['ridge_abs_coef'] / importance_df['ridge_abs_coef'].sum()
    
    importance_df = importance_df.sort_values('xgb_importance', ascending=False)
    
    return results_df, importance_df


def compute_shap_values(model, X, name="Model"):
    """Compute SHAP values for feature importance."""
    
    if not HAS_SHAP:
        print("SHAP not available, skipping...")
        return None
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    # Mean absolute SHAP value per feature
    mean_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        'feature': X.columns,
        f'{name}_shap_importance': mean_shap
    }).sort_values(f'{name}_shap_importance', ascending=False)
    
    return importance_df, shap_values


def compare_shap_importance(judges_shap_df, fan_shap_df):
    """Compare SHAP importance between judges and fan models."""
    
    merged = judges_shap_df.merge(fan_shap_df, on='feature', how='outer')
    merged = merged.fillna(0)
    
    # Calculate differential importance
    merged['importance_diff'] = (
        merged['judges_shap_importance'] - merged['fan_shap_importance']
    )
    merged['abs_diff'] = abs(merged['importance_diff'])
    
    # Sort by absolute difference
    merged = merged.sort_values('abs_diff', ascending=False)
    
    return merged


# ============================================================================
# Main Analysis
# ============================================================================

def main():
    print("=" * 70)
    print("Task 3: Demographic and Pro Dancer Impact Analysis")
    print("=" * 70)
    
    # Load and prepare data
    print("\n[1/5] Loading and merging data...")
    df = load_and_merge_data()
    
    print("\n[2/5] Creating pro dancer features...")
    df = create_pro_dancer_features(df)
    
    print("\n[3/5] Preparing features...")
    df = prepare_features(df)
    df, industry_cols, pro_cols, season_fe_cols, week_fe_cols = encode_categorical_features(df)
    
    # Define feature sets with fixed effects (replacing continuous week/season)
    base_features = [
        'age_centered', 'age_squared',
        'is_us', 'is_percentage_voting',
        'n_remaining',
        'pro_seasons_prior', 'pro_top3_rate',
        'avg_score_zscore'  # Control for actual performance
    ]
    
    # Add industry dummies and fixed effects
    feature_cols = base_features + industry_cols
    
    # Feature set with fixed effects (for more accurate models)
    feature_cols_fe = base_features + industry_cols + season_fe_cols + week_fe_cols
    
    # Feature set including pro dancer dummies (for correlation analysis)
    feature_cols_with_pros = base_features + industry_cols + pro_cols
    
    # Fill NA values for features used in modeling
    analysis_df = df.copy()
    analysis_df['avg_score_zscore'] = analysis_df['avg_score_zscore'].fillna(0)
    analysis_df['age_centered'] = analysis_df['age_centered'].fillna(0)
    analysis_df['age_squared'] = analysis_df['age_squared'].fillna(0)
    
    # Filter valid rows
    analysis_df = analysis_df[
        analysis_df[['logit_judges', 'logit_fan']].notna().all(axis=1)
    ].copy()
    
    print(f"\nAnalysis dataset: {len(analysis_df)} observations")
    
    # ====================================================================
    # OLS Baseline Models
    # ====================================================================
    print("\n[4/5] Building OLS regression models...")
    
    judges_model = build_ols_model(
        analysis_df, 'logit_judges', feature_cols, 
        name="Judges Score Model (logit)"
    )
    
    fan_model = build_ols_model(
        analysis_df, 'logit_fan', feature_cols,
        name="Fan Vote Model (logit)"
    )
    
    # Compare coefficients
    ols_comparison = compare_ols_coefficients(judges_model, fan_model, feature_cols)
    
    # Save OLS results
    ols_comparison.to_csv(OUTPUT_DIR / "task3_ols_results.csv", index=False)
    print(f"\nSaved OLS results to: {OUTPUT_DIR / 'task3_ols_results.csv'}")
    
    # Print key findings
    print("\n" + "=" * 60)
    print("Key OLS Coefficient Differences (p < 0.05)")
    print("=" * 60)
    sig_diff = ols_comparison[ols_comparison['diff_pval'] < 0.05].copy()
    if len(sig_diff) > 0:
        print(sig_diff[['variable', 'judges_coef', 'fan_coef', 'diff', 'diff_pval']].to_string())
    else:
        print("No statistically significant differences at p < 0.05")
    
    # ====================================================================
    # Pro Dancer Effect Correlation Analysis
    # ====================================================================
    print("\n" + "=" * 60)
    print("Pro Dancer Effect Correlation Analysis")
    print("=" * 60)
    
    # Build models with pro dancer dummies to extract their coefficients
    judges_model_with_pros = build_ols_model(
        analysis_df, 'logit_judges', feature_cols_with_pros, 
        name="Judges Model (with Pro Dummies)"
    )
    
    fan_model_with_pros = build_ols_model(
        analysis_df, 'logit_fan', feature_cols_with_pros,
        name="Fan Model (with Pro Dummies)"
    )
    
    # Analyze pro dancer correlation
    pro_effects_df, pro_correlation, pro_pvalue = analyze_pro_dancer_correlation(
        judges_model_with_pros, fan_model_with_pros, pro_cols
    )
    
    # Save pro dancer effects
    pro_effects_df.to_csv(OUTPUT_DIR / "task3_pro_dancer_effects.csv", index=False)
    print(f"\nSaved pro dancer effects to: {OUTPUT_DIR / 'task3_pro_dancer_effects.csv'}")
    
    print(f"\n*** KEY FINDING ***")
    print(f"Pearson correlation between pro dancer effects on judges vs fans:")
    print(f"  r = {pro_correlation:.3f}, p-value = {pro_pvalue:.4f}")
    print(f"  Number of pro dancers analyzed: {len(pro_effects_df)}")
    
    if pro_correlation > 0.5:
        interpretation = "Strong positive alignment - pros who boost judge scores also boost fan votes"
    elif pro_correlation > 0.3:
        interpretation = "Moderate positive alignment - some but not complete overlap in effects"
    elif pro_correlation > 0:
        interpretation = "Weak positive alignment - pro effects on judges and fans are largely independent"
    else:
        interpretation = "Negative/no alignment - pros affect judges and fans in different or opposite ways"
    
    print(f"  Interpretation: {interpretation}")
    
    # Show top divergent pros
    print(f"\nTop 5 Pro Dancers with Most Divergent Effects (judges vs fans):")
    print(pro_effects_df[['pro_dancer', 'judges_effect', 'fan_effect', 'effect_diff']].head(5).to_string())
    
    # ====================================================================
    # Industry Odds Ratios
    # ====================================================================
    print("\n" + "=" * 60)
    print("Industry Effects: Odds Ratio Analysis")
    print("=" * 60)
    
    # Compute odds ratios for judges model
    judges_or = compute_industry_odds_ratios(judges_model, industry_cols, "Judges")
    judges_or.to_csv(OUTPUT_DIR / "task3_industry_odds_ratios_judges.csv", index=False)
    print("\nJudges Model - Industry Odds Ratios (vs Actor baseline):")
    print(judges_or[['industry', 'odds_ratio', 'ci_95_lower', 'ci_95_upper', 'significant', 'interpretation']].to_string())
    
    # Compute odds ratios for fan model
    fan_or = compute_industry_odds_ratios(fan_model, industry_cols, "Fan")
    fan_or.to_csv(OUTPUT_DIR / "task3_industry_odds_ratios_fan.csv", index=False)
    print("\nFan Model - Industry Odds Ratios (vs Actor baseline):")
    print(fan_or[['industry', 'odds_ratio', 'ci_95_lower', 'ci_95_upper', 'significant', 'interpretation']].to_string())
    
    # ====================================================================
    # Performance Model (place_pct)
    # ====================================================================
    print("\n" + "=" * 60)
    print("Performance Model: How Much Do Features Explain Final Placement?")
    print("=" * 60)
    
    baseline_perf, full_perf, r2_baseline, r2_full = build_performance_model(
        analysis_df, feature_cols, industry_cols, pro_cols
    )
    
    # Save performance model results
    perf_summary = pd.DataFrame({
        'model': ['Baseline (demographics + pro)', 'Full (+ judges & fan shares)'],
        'r_squared': [r2_baseline, r2_full],
        'improvement': [0, r2_full - r2_baseline]
    })
    perf_summary.to_csv(OUTPUT_DIR / "task3_performance_model.csv", index=False)
    print(f"\nSaved performance model results to: {OUTPUT_DIR / 'task3_performance_model.csv'}")
    
    # ====================================================================
    # Models with Fixed Effects (for comparison)
    # ====================================================================
    print("\n" + "=" * 60)
    print("OLS Models with Season/Week Fixed Effects")
    print("=" * 60)
    
    judges_fe = build_ols_model(
        analysis_df, 'logit_judges', feature_cols_fe, 
        name="Judges Model (with Fixed Effects)"
    )
    
    fan_fe = build_ols_model(
        analysis_df, 'logit_fan', feature_cols_fe,
        name="Fan Model (with Fixed Effects)"
    )
    
    print(f"\nFixed Effects Model Comparison:")
    print(f"  Without FE: Judges R2={judges_model.rsquared:.3f}, Fan R2={fan_model.rsquared:.3f}")
    print(f"  With FE:    Judges R2={judges_fe.rsquared:.3f}, Fan R2={fan_fe.rsquared:.3f}")
    
    # ====================================================================
    # Machine Learning Model Comparison (XGBoost vs RF vs Ridge)
    # ====================================================================
    print("\n[5/5] Comparing Machine Learning Models...")
    
    # Prepare feature matrix for ML models
    xgb_features = base_features + ['industry_group', 'pro_group']
    X_ml = analysis_df[xgb_features].copy()
    
    # Run model comparison
    ml_comparison, ml_importance = compare_ml_models(
        X_ml.copy(),
        analysis_df['logit_judges'].copy(),
        analysis_df['logit_fan'].copy(),
        feature_names=xgb_features
    )
    
    # Save model comparison results
    ml_comparison.to_csv(OUTPUT_DIR / "task3_ml_model_comparison.csv", index=False)
    ml_importance.to_csv(OUTPUT_DIR / "task3_ml_feature_importance.csv", index=False)
    print(f"\nSaved ML model comparison to: {OUTPUT_DIR / 'task3_ml_model_comparison.csv'}")
    print(f"Saved ML feature importance to: {OUTPUT_DIR / 'task3_ml_feature_importance.csv'}")
    
    # Print top features by each model
    print("\n" + "=" * 60)
    print("Top 5 Features by Each Model (Normalized Importance)")
    print("=" * 60)
    print(ml_importance[['feature', 'xgb_norm', 'rf_norm', 'ridge_norm']].head(5).to_string())
    
    # ====================================================================
    # XGBoost + SHAP Analysis (detailed)
    # ====================================================================
    print("\n" + "=" * 60)
    print("XGBoost SHAP Analysis for Interpretability")
    print("=" * 60)
    
    # Encode categorical for XGBoost
    X_xgb = X_ml.copy()
    for col in ['industry_group', 'pro_group']:
        le = LabelEncoder()
        X_xgb[col] = le.fit_transform(X_xgb[col].astype(str))
    
    # Train models
    judges_xgb, X_j, y_j = train_xgboost_model(
        X_xgb.copy(), analysis_df['logit_judges'].copy(),
        name="Judges"
    )
    
    fan_xgb, X_f, y_f = train_xgboost_model(
        X_xgb.copy(), analysis_df['logit_fan'].copy(),
        name="Fan"
    )
    
    # SHAP analysis
    if HAS_SHAP:
        j_shap_df, j_shap_vals = compute_shap_values(judges_xgb, X_j, "judges")
        f_shap_df, f_shap_vals = compute_shap_values(fan_xgb, X_f, "fan")
        
        shap_comparison = compare_shap_importance(j_shap_df, f_shap_df)
        shap_comparison.to_csv(OUTPUT_DIR / "task3_shap_importance.csv", index=False)
        print(f"\nSaved SHAP importance to: {OUTPUT_DIR / 'task3_shap_importance.csv'}")
        
        # Print top differential features
        print("\n" + "=" * 60)
        print("Top Features by Differential SHAP Importance")
        print("=" * 60)
        print(shap_comparison.head(10).to_string())
    
    # ====================================================================
    # Summary Output
    # ====================================================================
    
    # Create differential impact summary
    summary_data = []
    
    # Age impact
    age_j = judges_model.params.get('age_centered', 0)
    age_f = fan_model.params.get('age_centered', 0)
    summary_data.append({
        'factor': 'Age (per year)',
        'judges_effect': age_j,
        'fan_effect': age_f,
        'differential': age_j - age_f,
        'interpretation': 'Positive = older celebrities favored'
    })
    
    # Voting method
    vot_j = judges_model.params.get('is_percentage_voting', 0)
    vot_f = fan_model.params.get('is_percentage_voting', 0)
    summary_data.append({
        'factor': 'Percentage Voting',
        'judges_effect': vot_j,
        'fan_effect': vot_f,
        'differential': vot_j - vot_f,
        'interpretation': 'Effect of percentage vs rank-based voting'
    })
    
    # Pro experience
    pro_j = judges_model.params.get('pro_seasons_prior', 0)
    pro_f = fan_model.params.get('pro_seasons_prior', 0)
    summary_data.append({
        'factor': 'Pro Dancer Experience',
        'judges_effect': pro_j,
        'fan_effect': pro_f,
        'differential': pro_j - pro_f,
        'interpretation': 'Effect of pro dancer prior seasons'
    })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(OUTPUT_DIR / "task3_differential_impact.csv", index=False)
    print(f"\nSaved differential impact summary to: {OUTPUT_DIR / 'task3_differential_impact.csv'}")
    
    # Final summary
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print(f"""
Key Findings Summary:
---------------------
1. Age Effect: 
   - Judges: {age_j:.4f} per year
   - Fans: {age_f:.4f} per year
   - {'Judges favor older contestants more' if age_j > age_f else 'Fans favor older contestants more'}

2. Pro Dancer Experience:
   - Judges: {pro_j:.4f} per prior season
   - Fans: {pro_f:.4f} per prior season
   - {'Pro experience matters more for judges' if pro_j > pro_f else 'Pro experience matters more for fans'}

3. Pro Dancer Identity Correlation:
   - Pearson r = {pro_correlation:.3f} (p = {pro_pvalue:.4f})
   - This measures whether pros who boost judge scores also boost fan votes

4. Performance Model (place_pct):
   - Baseline R2 (demographics + pro only): {r2_baseline:.3f}
   - Full R2 (+ judges & fan shares): {r2_full:.3f}
   - Improvement: +{r2_full - r2_baseline:.3f}

5. Voting Method Impact:
   - Coefficient difference: {vot_j - vot_f:.4f}

Output Files:
- task3_ols_results.csv: Full OLS coefficient comparison
- task3_shap_importance.csv: SHAP feature importance comparison
- task3_differential_impact.csv: Summary of differential impacts
- task3_pro_dancer_effects.csv: Pro dancer effects on judges vs fans
- task3_industry_odds_ratios_judges.csv: Industry odds ratios for judges
- task3_industry_odds_ratios_fan.csv: Industry odds ratios for fans
- task3_performance_model.csv: Performance model R2 comparison
""")
    
    return df, ols_comparison, shap_comparison if HAS_SHAP else None


if __name__ == "__main__":
    df, ols_results, shap_results = main()
