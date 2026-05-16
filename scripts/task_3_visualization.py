"""
Task 3 Visualizations: Demographic and Professional Dancer Impact Analysis

This script creates comprehensive visualizations for Task 3 analysis results,
showing how pro dancers and celebrity characteristics impact competition
performance, and whether these factors affect judges' scores and fan votes differently.

Reads from:
    2026_MCM_C/data/processed/task3_*.csv
Writes figures to:
    2026_MCM_C/figs/task3/

Run:
    python task_3_visualization.py --project-dir 2026_MCM_C
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
from scipy import stats

sys.dont_write_bytecode = True

# ============================================================================
# Configuration and Style
# ============================================================================

# Unified color palette for consistent style
COLORS = {
    'judges': '#2E86AB',      # Blue for judges
    'fans': '#E94F37',        # Red/Orange for fans  
    'primary': '#1D3557',     # Dark blue
    'secondary': '#457B9D',   # Medium blue
    'accent': '#E63946',      # Red accent
    'positive': '#2A9D8F',    # Teal/green for positive
    'negative': '#E76F51',    # Coral for negative
    'neutral': '#8D99AE',     # Gray
    'background': '#F8F9FA',  # Light background
    'grid': '#DEE2E6',        # Grid color
}

# Color palettes for different categories
INDUSTRY_PALETTE = sns.color_palette("husl", 12)
PRO_PALETTE = sns.color_palette("Set2", 10)
MODEL_PALETTE = ['#2E86AB', '#E94F37', '#2A9D8F']


def set_research_style() -> None:
    """Set consistent research-quality plot style."""
    plt.rcParams.update({
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.edgecolor': '#333333',
        'axes.linewidth': 1.2,
        'axes.grid': True,
        'axes.axisbelow': True,
        'grid.color': COLORS['grid'],
        'grid.linewidth': 0.8,
        'grid.alpha': 0.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.titlepad': 12,
        'axes.labelpad': 8,
        'axes.titlesize': 14,
        'axes.labelsize': 11,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'legend.frameon': False,
        'legend.borderaxespad': 0.8,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans', 'Liberation Sans'],
    })
    sns.set_palette("colorblind")


def ensure_dir(p: Path) -> Path:
    """Create directory if it doesn't exist."""
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_figure(fig: plt.Figure, out_dir: Path, name: str, formats: Iterable[str] = ('png',)) -> None:
    """Save figure in multiple formats."""
    out_dir = ensure_dir(out_dir)
    for fmt in formats:
        fig.savefig(out_dir / f"{name}.{fmt}", bbox_inches='tight', facecolor='white')
    print(f"  Saved: {name}")


def _read_csv(p: Path) -> Optional[pd.DataFrame]:
    """Safely read CSV file."""
    if not p.exists():
        print(f"  Warning: {p.name} not found")
        return None
    return pd.read_csv(p, na_values=['NA', 'N/A', ''])


# ============================================================================
# Data Loading
# ============================================================================

def load_task3_data(processed_dir: Path) -> dict:
    """Load all Task 3 output files."""
    data = {}
    
    files_to_load = [
        'task3_ols_results.csv',
        'task3_shap_importance.csv',
        'task3_differential_impact.csv',
        'task3_pro_dancer_effects.csv',
        'task3_industry_odds_ratios_judges.csv',
        'task3_industry_odds_ratios_fan.csv',
        'task3_ml_model_comparison.csv',
        'task3_ml_feature_importance.csv',
        'task3_performance_model.csv',
        'merged_data.csv',
        'estimated_fan_votes_final.csv',
    ]
    
    for filename in files_to_load:
        key = filename.replace('.csv', '').replace('task3_', '')
        df = _read_csv(processed_dir / filename)
        if df is not None:
            data[key] = df
            
    return data


# ============================================================================
# Visualization Functions
# ============================================================================


def plot_industry_odds_ratios(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 3: Industry odds ratios comparison - forest plot style.
    Shows which industries have advantages for judges vs fans.
    """
    judges_or = data.get('industry_odds_ratios_judges')
    fan_or = data.get('industry_odds_ratios_fan')
    
    if judges_or is None or fan_or is None:
        return
    
    # Merge and prepare data
    merged = judges_or.merge(fan_or, on='industry', suffixes=('_judges', '_fan'))
    merged = merged.sort_values('odds_ratio_judges', ascending=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    y_pos = np.arange(len(merged))
    marker_size = 80
    
    # Judges odds ratios with CI
    ax.errorbar(merged['odds_ratio_judges'], y_pos - 0.15, 
               xerr=[merged['odds_ratio_judges'] - merged['ci_95_lower_judges'],
                     merged['ci_95_upper_judges'] - merged['odds_ratio_judges']],
               fmt='o', color=COLORS['judges'], markersize=8, capsize=4,
               label='Judges Model', elinewidth=1.5, capthick=1.5, alpha=0.9)
    
    # Fan odds ratios with CI
    ax.errorbar(merged['odds_ratio_fan'], y_pos + 0.15,
               xerr=[merged['odds_ratio_fan'] - merged['ci_95_lower_fan'],
                     merged['ci_95_upper_fan'] - merged['odds_ratio_fan']],
               fmt='s', color=COLORS['fans'], markersize=8, capsize=4,
               label='Fan Model', elinewidth=1.5, capthick=1.5, alpha=0.9)
    
    # Reference line at OR=1
    ax.axvline(1, color='black', linewidth=1.5, linestyle='--', alpha=0.7)
    
    # Shade regions
    ax.axvspan(0, 1, alpha=0.05, color='red')
    ax.axvspan(1, ax.get_xlim()[1] if ax.get_xlim()[1] > 2 else 2.5, alpha=0.05, color='green')
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(merged['industry'])
    ax.set_xlabel('Odds Ratio (vs Actor baseline)', fontsize=12)
    ax.set_title('Industry Effects: Odds Ratios for Judges vs Fan Scores\n(OR > 1 = higher odds, OR < 1 = lower odds)', 
                fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    ax.set_xscale('log')
    ax.set_xlim(0.3, 3)
    
    # Add grid
    ax.xaxis.grid(True, alpha=0.3)
    
    fig.tight_layout()
    save_figure(fig, out_dir, 'fig3_industry_odds_ratios', formats)
    plt.close(fig)


def plot_ml_model_comparison(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 6: ML model comparison - enhanced scientific visualization.
    Compares XGBoost, Random Forest, and Ridge Regression with comprehensive metrics.
    """
    if 'ml_model_comparison' not in data:
        return
    
    df = data['ml_model_comparison'].copy()
    
    # Create a sophisticated 2x2 layout
    fig = plt.figure(figsize=(14, 10))
    
    # Define colors for models
    model_colors = {'XGBoost': '#1E88E5', 'Random Forest': '#43A047', 'Ridge Regression': '#E53935'}
    
    # ===============================
    # Panel A: Enhanced Bar Chart with Error Bars
    # ===============================
    ax1 = fig.add_subplot(2, 2, 1)
    
    x = np.arange(len(df))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, df['judges_r2_mean'], width, 
                   yerr=df['judges_r2_std'] * 1.96, capsize=4,
                   label='Judges Score', color=COLORS['judges'], alpha=0.85,
                   edgecolor='#1a5276', linewidth=1.5)
    
    bars2 = ax1.bar(x + width/2, df['fan_r2_mean'], width,
                   yerr=df['fan_r2_std'] * 1.96, capsize=4,
                   label='Fan Vote', color=COLORS['fans'], alpha=0.85,
                   edgecolor='#922b21', linewidth=1.5)
    
    ax1.set_ylabel('Cross-Validated R²', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Model', fontsize=11)
    ax1.set_title('(A) Model Performance Comparison\n(5-Fold CV with 95% CI)', 
                 fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['XGBoost', 'Random\nForest', 'Ridge'], fontsize=10)
    ax1.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
    ax1.set_ylim(0, 1.15)
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='_nolegend_')
    
    # Add value labels with improved styling
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 5), textcoords='offset points', ha='center', va='bottom', 
                    fontsize=9, fontweight='bold', color=COLORS['judges'])
    for bar in bars2:
        height = bar.get_height()
        ax1.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 5), textcoords='offset points', ha='center', va='bottom', 
                    fontsize=9, fontweight='bold', color=COLORS['fans'])
    
    # ===============================
    # Panel B: R² Gap Analysis (Judges - Fan)
    # ===============================
    ax2 = fig.add_subplot(2, 2, 2)
    
    df['r2_gap'] = df['judges_r2_mean'] - df['fan_r2_mean']
    colors = [model_colors[m] for m in df['model']]
    
    bars_gap = ax2.barh(df['model'], df['r2_gap'], color=colors, alpha=0.85,
                       edgecolor='black', linewidth=1.2, height=0.6)
    
    ax2.set_xlabel('R² Gap (Judges − Fan)', fontsize=11, fontweight='bold')
    ax2.set_title('(B) Predictability Gap Analysis\n(Higher = Better Judge Prediction)', 
                 fontsize=12, fontweight='bold')
    ax2.axvline(x=0, color='black', linewidth=1.5)
    
    # Add value annotations
    for i, (bar, gap) in enumerate(zip(bars_gap, df['r2_gap'])):
        ax2.annotate(f'{gap:.3f}', xy=(gap + 0.02, bar.get_y() + bar.get_height()/2),
                    va='center', fontsize=10, fontweight='bold')
    
    # Shade interpretation regions
    ax2.axvspan(0, 0.8, alpha=0.1, color='green')
    ax2.text(0.45, 2.5, 'Judges more\npredictable', fontsize=9, 
            alpha=0.7, ha='center', style='italic')
    
    # ===============================
    # Panel C: Model Characteristics Radar
    # ===============================
    ax3 = fig.add_subplot(2, 2, 3, projection='polar')
    
    # Define metrics for radar chart (normalized 0-1)
    categories = ['Judge R²', 'Fan R²', 'Interp.', 'Stability', 'Speed']
    N = len(categories)
    
    # Normalized scores for each model
    xgb_scores = [df[df['model']=='XGBoost']['judges_r2_mean'].values[0], 
                  df[df['model']=='XGBoost']['fan_r2_mean'].values[0],
                  0.6, 0.85, 0.7]  # interpretability, stability, speed (estimated)
    rf_scores = [df[df['model']=='Random Forest']['judges_r2_mean'].values[0],
                 df[df['model']=='Random Forest']['fan_r2_mean'].values[0],
                 0.65, 0.90, 0.5]
    ridge_scores = [df[df['model']=='Ridge Regression']['judges_r2_mean'].values[0],
                    df[df['model']=='Ridge Regression']['fan_r2_mean'].values[0],
                    0.95, 0.75, 0.95]
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    xgb_scores += xgb_scores[:1]
    rf_scores += rf_scores[:1]
    ridge_scores += ridge_scores[:1]
    
    ax3.plot(angles, xgb_scores, 'o-', linewidth=2, label='XGBoost', 
            color=model_colors['XGBoost'], markersize=6)
    ax3.fill(angles, xgb_scores, alpha=0.15, color=model_colors['XGBoost'])
    
    ax3.plot(angles, rf_scores, 's-', linewidth=2, label='Random Forest',
            color=model_colors['Random Forest'], markersize=6)
    ax3.fill(angles, rf_scores, alpha=0.15, color=model_colors['Random Forest'])
    
    ax3.plot(angles, ridge_scores, '^-', linewidth=2, label='Ridge',
            color=model_colors['Ridge Regression'], markersize=6)
    ax3.fill(angles, ridge_scores, alpha=0.15, color=model_colors['Ridge Regression'])
    
    ax3.set_xticks(angles[:-1])
    ax3.set_xticklabels(categories, fontsize=10)
    ax3.set_ylim(0, 1)
    ax3.set_title('(C) Model Characteristics\n(Multi-dimensional Comparison)', 
                 fontsize=12, fontweight='bold', pad=20)
    ax3.legend(loc='lower left', bbox_to_anchor=(-0.1, -0.15), ncol=3, fontsize=9)
    
    # ===============================
    # Panel D: Model Selection Summary Table
    # ===============================
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')
    
    # Create summary table
    table_data = [
        ['Metric', 'XGBoost', 'Random Forest', 'Ridge'],
        ['Judge R²', f"{df[df['model']=='XGBoost']['judges_r2_mean'].values[0]:.3f}",
                     f"{df[df['model']=='Random Forest']['judges_r2_mean'].values[0]:.3f}",
                     f"{df[df['model']=='Ridge Regression']['judges_r2_mean'].values[0]:.3f}"],
        ['Fan R²', f"{df[df['model']=='XGBoost']['fan_r2_mean'].values[0]:.3f}",
                   f"{df[df['model']=='Random Forest']['fan_r2_mean'].values[0]:.3f}",
                   f"{df[df['model']=='Ridge Regression']['fan_r2_mean'].values[0]:.3f}"],
        ['Interpretability', 'Medium', 'Medium', 'High ★'],
        ['Non-linearity', 'Yes ★', 'Yes ★', 'No'],
        ['Best For', 'SHAP Analysis', 'Importance', 'Coefficients'],
    ]
    
    table = ax4.table(cellText=table_data, loc='center', cellLoc='center',
                     colWidths=[0.25, 0.25, 0.25, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    
    # Style the header row
    for j in range(4):
        table[(0, j)].set_facecolor('#34495e')
        table[(0, j)].set_text_props(color='white', fontweight='bold')
    
    # Alternate row colors
    for i in range(1, len(table_data)):
        for j in range(4):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')
            else:
                table[(i, j)].set_facecolor('white')
    
    ax4.set_title('(D) Model Selection Guide', fontsize=12, fontweight='bold', pad=10)
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig6_ml_model_comparison', formats)
    plt.close(fig)


def plot_ml_model_radar_chart(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 6b: ML model radar chart - standalone version.
    Shows multi-dimensional comparison of XGBoost, Random Forest, and Ridge Regression.
    """
    if 'ml_model_comparison' not in data:
        return
    
    df = data['ml_model_comparison'].copy()
    
    # Create standalone radar chart with enhanced styling
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))
    
    # Define colors for models
    model_colors = {
        'XGBoost': '#1E88E5', 
        'Random Forest': '#43A047', 
        'Ridge Regression': '#E53935'
    }
    
    # Define metrics for radar chart (normalized 0-1)
    categories = ['Judge R²', 'Fan R²', 'Interpretability', 'Stability', 'Speed']
    N = len(categories)
    
    # Normalized scores for each model (based on actual CV results + estimated metrics)
    xgb_scores = [
        df[df['model']=='XGBoost']['judges_r2_mean'].values[0], 
        df[df['model']=='XGBoost']['fan_r2_mean'].values[0],
        0.60,  # interpretability (needs SHAP)
        0.85,  # stability
        0.70   # speed
    ]
    rf_scores = [
        df[df['model']=='Random Forest']['judges_r2_mean'].values[0],
        df[df['model']=='Random Forest']['fan_r2_mean'].values[0],
        0.65,  # interpretability (feature importance)
        0.90,  # stability (ensemble)
        0.50   # speed (slower)
    ]
    ridge_scores = [
        df[df['model']=='Ridge Regression']['judges_r2_mean'].values[0],
        df[df['model']=='Ridge Regression']['fan_r2_mean'].values[0],
        0.95,  # interpretability (direct coefficients)
        0.75,  # stability
        0.95   # speed (fastest)
    ]
    
    # Calculate angles for each axis
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the loop
    
    # Close the polygon
    xgb_scores += xgb_scores[:1]
    rf_scores += rf_scores[:1]
    ridge_scores += ridge_scores[:1]
    
    # Plot XGBoost
    ax.plot(angles, xgb_scores, 'o-', linewidth=2.5, label='XGBoost', 
            color=model_colors['XGBoost'], markersize=8)
    ax.fill(angles, xgb_scores, alpha=0.20, color=model_colors['XGBoost'])
    
    # Plot Random Forest
    ax.plot(angles, rf_scores, 's-', linewidth=2.5, label='Random Forest',
            color=model_colors['Random Forest'], markersize=8)
    ax.fill(angles, rf_scores, alpha=0.20, color=model_colors['Random Forest'])
    
    # Plot Ridge Regression
    ax.plot(angles, ridge_scores, '^-', linewidth=2.5, label='Ridge Regression',
            color=model_colors['Ridge Regression'], markersize=8)
    ax.fill(angles, ridge_scores, alpha=0.20, color=model_colors['Ridge Regression'])
    
    # Set category labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12, fontweight='bold')
    
    # Set radial limits and grid
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9, color='gray')
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.xaxis.grid(True, linestyle='-', alpha=0.3)
    
    # Title and legend
    ax.set_title('Model Characteristics Comparison\n(Multi-dimensional Evaluation)', 
                 fontsize=14, fontweight='bold', pad=25)
    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.05), fontsize=11, 
             frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig6_ml_radar_chart', formats)
    plt.close(fig)


def plot_ml_model_performance_panels(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 6c: ML model performance panels - only the left two panels side by side.
    (A) Model Performance Comparison bar chart
    (B) Predictability Gap Analysis
    """
    if 'ml_model_comparison' not in data:
        return
    
    df = data['ml_model_comparison'].copy()
    
    # Create 1x2 layout
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Define colors for models
    model_colors = {'XGBoost': '#1E88E5', 'Random Forest': '#43A047', 'Ridge Regression': '#E53935'}
    
    # ===============================
    # Panel A: Enhanced Bar Chart with Error Bars
    # ===============================
    ax1 = axes[0]
    
    x = np.arange(len(df))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, df['judges_r2_mean'], width, 
                   yerr=df['judges_r2_std'] * 1.96, capsize=4,
                   label='Judges Score', color=COLORS['judges'], alpha=0.85,
                   edgecolor='#1a5276', linewidth=1.5)
    
    bars2 = ax1.bar(x + width/2, df['fan_r2_mean'], width,
                   yerr=df['fan_r2_std'] * 1.96, capsize=4,
                   label='Fan Vote', color=COLORS['fans'], alpha=0.85,
                   edgecolor='#922b21', linewidth=1.5)
    
    ax1.set_ylabel('Cross-Validated R²', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_title('(A) Model Performance Comparison\n(5-Fold CV with 95% CI)', 
                 fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['XGBoost', 'Random\nForest', 'Ridge'], fontsize=11)
    ax1.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, fontsize=10)
    ax1.set_ylim(0, 1.15)
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='_nolegend_')
    
    # Add value labels with improved styling
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 6), textcoords='offset points', ha='center', va='bottom', 
                    fontsize=10, fontweight='bold', color=COLORS['judges'])
    for bar in bars2:
        height = bar.get_height()
        ax1.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 6), textcoords='offset points', ha='center', va='bottom', 
                    fontsize=10, fontweight='bold', color=COLORS['fans'])
    
    # Add grid
    ax1.yaxis.grid(True, alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)
    
    # ===============================
    # Panel B: R² Gap Analysis (Judges - Fan)
    # ===============================
    ax2 = axes[1]
    
    df['r2_gap'] = df['judges_r2_mean'] - df['fan_r2_mean']
    colors = [model_colors[m] for m in df['model']]
    
    bars_gap = ax2.barh(df['model'], df['r2_gap'], color=colors, alpha=0.85,
                       edgecolor='black', linewidth=1.2, height=0.6)
    
    ax2.set_xlabel('R² Gap (Judges − Fan)', fontsize=12, fontweight='bold')
    ax2.set_title('(B) Predictability Gap Analysis\n(Higher = Better Judge Prediction)', 
                 fontsize=13, fontweight='bold')
    ax2.axvline(x=0, color='black', linewidth=1.5)
    
    # Add value annotations
    for bar, gap in zip(bars_gap, df['r2_gap']):
        ax2.annotate(f'{gap:.3f}', xy=(gap + 0.02, bar.get_y() + bar.get_height()/2),
                    va='center', fontsize=11, fontweight='bold')
    
    # Shade interpretation regions
    ax2.axvspan(0, 0.8, alpha=0.08, color='green')
    ax2.text(0.5, 2.3, 'Judges scores\nmore predictable', fontsize=10, 
            alpha=0.7, ha='center', style='italic')
    
    # Add grid
    ax2.xaxis.grid(True, alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)
    ax2.set_xlim(0, 0.75)
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig6_ml_performance_panels', formats)
    plt.close(fig)


def plot_ml_model_bar_radar(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 6d: ML model bar chart + radar chart side by side.
    (A) Model Performance Comparison bar chart
    (C) Model Characteristics Radar
    """
    if 'ml_model_comparison' not in data:
        return
    
    df = data['ml_model_comparison'].copy()
    
    # Create 1x2 layout with different subplot types
    fig = plt.figure(figsize=(14, 6))
    
    # Define colors for models
    model_colors = {'XGBoost': '#1E88E5', 'Random Forest': '#43A047', 'Ridge Regression': '#E53935'}
    
    # ===============================
    # Panel A: Enhanced Bar Chart with Error Bars
    # ===============================
    ax1 = fig.add_subplot(1, 2, 1)
    
    x = np.arange(len(df))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, df['judges_r2_mean'], width, 
                   yerr=df['judges_r2_std'] * 1.96, capsize=4,
                   label='Judges Score', color=COLORS['judges'], alpha=0.85,
                   edgecolor='#1a5276', linewidth=1.5)
    
    bars2 = ax1.bar(x + width/2, df['fan_r2_mean'], width,
                   yerr=df['fan_r2_std'] * 1.96, capsize=4,
                   label='Fan Vote', color=COLORS['fans'], alpha=0.85,
                   edgecolor='#922b21', linewidth=1.5)
    
    ax1.set_ylabel('Cross-Validated R²', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_title('(A) Model Performance Comparison\n(5-Fold CV with 95% CI)', 
                 fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['XGBoost', 'Random\nForest', 'Ridge'], fontsize=11)
    ax1.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, fontsize=10)
    ax1.set_ylim(0, 1.15)
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='_nolegend_')
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 6), textcoords='offset points', ha='center', va='bottom', 
                    fontsize=10, fontweight='bold', color=COLORS['judges'])
    for bar in bars2:
        height = bar.get_height()
        ax1.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 6), textcoords='offset points', ha='center', va='bottom', 
                    fontsize=10, fontweight='bold', color=COLORS['fans'])
    
    ax1.yaxis.grid(True, alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)
    
    # ===============================
    # Panel C: Model Characteristics Radar
    # ===============================
    ax2 = fig.add_subplot(1, 2, 2, projection='polar')
    
    categories = ['Judge R²', 'Fan R²', 'Interp.', 'Stability', 'Speed']
    N = len(categories)
    
    xgb_scores = [df[df['model']=='XGBoost']['judges_r2_mean'].values[0], 
                  df[df['model']=='XGBoost']['fan_r2_mean'].values[0],
                  0.6, 0.85, 0.7]
    rf_scores = [df[df['model']=='Random Forest']['judges_r2_mean'].values[0],
                 df[df['model']=='Random Forest']['fan_r2_mean'].values[0],
                 0.65, 0.90, 0.5]
    ridge_scores = [df[df['model']=='Ridge Regression']['judges_r2_mean'].values[0],
                    df[df['model']=='Ridge Regression']['fan_r2_mean'].values[0],
                    0.95, 0.75, 0.95]
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    xgb_scores += xgb_scores[:1]
    rf_scores += rf_scores[:1]
    ridge_scores += ridge_scores[:1]
    
    ax2.plot(angles, xgb_scores, 'o-', linewidth=2.5, label='XGBoost', 
            color=model_colors['XGBoost'], markersize=7)
    ax2.fill(angles, xgb_scores, alpha=0.18, color=model_colors['XGBoost'])
    
    ax2.plot(angles, rf_scores, 's-', linewidth=2.5, label='Random Forest',
            color=model_colors['Random Forest'], markersize=7)
    ax2.fill(angles, rf_scores, alpha=0.18, color=model_colors['Random Forest'])
    
    ax2.plot(angles, ridge_scores, '^-', linewidth=2.5, label='Ridge',
            color=model_colors['Ridge Regression'], markersize=7)
    ax2.fill(angles, ridge_scores, alpha=0.18, color=model_colors['Ridge Regression'])
    
    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(categories, fontsize=11, fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.set_title('(C) Model Characteristics\n(Multi-dimensional Comparison)', 
                 fontsize=13, fontweight='bold', pad=20)
    ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.05), fontsize=10,
              frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig6_ml_bar_radar', formats)
    plt.close(fig)


def plot_ml_model_performance_detailed(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 16: Detailed ML model performance heatmap.
    Shows cross-validation scores across folds for each model.
    """
    if 'ml_model_comparison' not in data:
        return
    
    df = data['ml_model_comparison'].copy()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Create performance matrix
    models = df['model'].tolist()
    
    # Performance heatmap data
    perf_data = pd.DataFrame({
        'Model': models,
        'Judge R² Mean': df['judges_r2_mean'],
        'Judge R² Std': df['judges_r2_std'],
        'Fan R² Mean': df['fan_r2_mean'],
        'Fan R² Std': df['fan_r2_std'],
    }).set_index('Model')
    
    # Left panel: Mean R² heatmap
    mean_matrix = perf_data[['Judge R² Mean', 'Fan R² Mean']]
    mean_matrix.columns = ['Judges', 'Fans']
    
    sns.heatmap(mean_matrix, annot=True, fmt='.3f', cmap='RdYlGn', center=0.5,
               linewidths=2, cbar_kws={'label': 'R²'}, ax=axes[0],
               vmin=0, vmax=1, annot_kws={'fontsize': 14, 'fontweight': 'bold'})
    axes[0].set_title('Mean Cross-Validated R²\n(Higher is Better)', 
                     fontsize=13, fontweight='bold')
    axes[0].set_ylabel('')
    
    # Right panel: Coefficient of Variation (stability)
    cv_data = pd.DataFrame({
        'Judges CV': df['judges_r2_std'] / df['judges_r2_mean'],
        'Fans CV': df['fan_r2_std'] / df['fan_r2_mean'],
    }, index=models)
    
    sns.heatmap(cv_data, annot=True, fmt='.2%', cmap='RdYlGn_r', center=0.1,
               linewidths=2, cbar_kws={'label': 'CV (Std/Mean)'}, ax=axes[1],
               vmin=0, vmax=0.3, annot_kws={'fontsize': 14, 'fontweight': 'bold'})
    axes[1].set_title('Model Stability (CV)\n(Lower is Better)', 
                     fontsize=13, fontweight='bold')
    axes[1].set_ylabel('')
    
    fig.suptitle('Machine Learning Model Evaluation: XGBoost vs Random Forest vs Ridge',
                fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig16_ml_performance_detailed', formats)
    plt.close(fig)


def plot_model_coefficient_comparison(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 17: Compare feature coefficients/importance across all three models.
    """
    if 'ml_feature_importance' not in data:
        return
    
    df = data['ml_feature_importance'].copy()
    
    # Get top 8 features
    df['avg_importance'] = (df['xgb_norm'] + df['rf_norm'] + df['ridge_norm']) / 3
    df = df.nlargest(8, 'avg_importance')
    df = df.sort_values('avg_importance', ascending=True)
    
    # Create readable labels
    label_map = {
        'age_centered': 'Age',
        'age_squared': 'Age²',
        'is_us': 'US Origin',
        'is_percentage_voting': 'Voting Method',
        'n_remaining': 'Contestants Left',
        'pro_seasons_prior': 'Pro Experience',
        'pro_top3_rate': 'Pro Win Rate',
        'avg_score_zscore': 'Dance Quality',
        'industry_group': 'Industry',
        'pro_group': 'Pro Dancer',
    }
    df['label'] = df['feature'].map(label_map).fillna(df['feature'])
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    y = np.arange(len(df))
    height = 0.25
    
    # Model colors with gradients
    colors = ['#1E88E5', '#43A047', '#E53935']
    
    bars1 = ax.barh(y - height, df['xgb_norm'], height, label='XGBoost', 
                   color=colors[0], alpha=0.85, edgecolor='#1565C0', linewidth=1)
    bars2 = ax.barh(y, df['rf_norm'], height, label='Random Forest',
                   color=colors[1], alpha=0.85, edgecolor='#2E7D32', linewidth=1)
    bars3 = ax.barh(y + height, df['ridge_norm'], height, label='Ridge Regression',
                   color=colors[2], alpha=0.85, edgecolor='#C62828', linewidth=1)
    
    ax.set_yticks(y)
    ax.set_yticklabels(df['label'], fontsize=11)
    ax.set_xlabel('Normalized Feature Importance', fontsize=12, fontweight='bold')
    ax.set_title('Feature Importance Comparison Across ML Models\n(XGBoost vs Random Forest vs Ridge Regression)',
                fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', frameon=True, fancybox=True, shadow=True, fontsize=10)
    
    # Add grid
    ax.xaxis.grid(True, alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    # Add correlation annotation
    corr_xgb_rf = np.corrcoef(df['xgb_norm'], df['rf_norm'])[0, 1]
    corr_xgb_ridge = np.corrcoef(df['xgb_norm'], df['ridge_norm'])[0, 1]
    corr_rf_ridge = np.corrcoef(df['rf_norm'], df['ridge_norm'])[0, 1]
    
    ax.text(0.98, 0.02, f'Correlations:\nXGB-RF: {corr_xgb_rf:.2f}\nXGB-Ridge: {corr_xgb_ridge:.2f}\nRF-Ridge: {corr_rf_ridge:.2f}',
           transform=ax.transAxes, fontsize=9, verticalalignment='bottom', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig17_model_coefficient_comparison', formats)
    plt.close(fig)


def plot_feature_importance_comparison(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 7: Feature importance across different ML models.
    """
    if 'ml_feature_importance' not in data:
        return
    
    df = data['ml_feature_importance'].copy()
    
    # Get top 8 features by average importance
    df['avg_norm'] = (df['xgb_norm'] + df['rf_norm'] + df['ridge_norm']) / 3
    df = df.nlargest(8, 'avg_norm')
    df = df.sort_values('avg_norm', ascending=True)
    
    # Create readable labels
    label_map = {
        'age_centered': 'Age',
        'age_squared': 'Age²',
        'is_us': 'US Origin',
        'is_percentage_voting': 'Percentage Voting Era',
        'n_remaining': 'Contestants Remaining',
        'pro_seasons_prior': 'Pro Experience',
        'pro_top3_rate': 'Pro Win Rate',
        'avg_score_zscore': 'Dance Quality',
        'industry_group': 'Industry',
        'pro_group': 'Pro Dancer',
    }
    df['label'] = df['feature'].map(label_map).fillna(df['feature'])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    y_pos = np.arange(len(df))
    bar_height = 0.25
    
    ax.barh(y_pos - bar_height, df['xgb_norm'], bar_height, 
           label='XGBoost', color=MODEL_PALETTE[0], alpha=0.85)
    ax.barh(y_pos, df['rf_norm'], bar_height,
           label='Random Forest', color=MODEL_PALETTE[1], alpha=0.85)
    ax.barh(y_pos + bar_height, df['ridge_norm'], bar_height,
           label='Ridge Regression', color=MODEL_PALETTE[2], alpha=0.85)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df['label'])
    ax.set_xlabel('Normalized Importance', fontsize=12)
    ax.set_title('Feature Importance Across ML Models', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    
    fig.tight_layout()
    save_figure(fig, out_dir, 'fig7_feature_importance', formats)
    plt.close(fig)


def plot_shap_importance(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 8: SHAP importance comparison between judges and fans models.
    """
    if 'shap_importance' not in data:
        return
    
    df = data['shap_importance'].copy()
    
    # Get top features by total importance
    df['total_importance'] = df['judges_shap_importance'].fillna(0) + df['fan_shap_importance'].fillna(0)
    df = df.nlargest(10, 'total_importance')
    df = df.sort_values('total_importance', ascending=True)
    
    # Create readable labels
    label_map = {
        'age_centered': 'Age',
        'age_squared': 'Age²',
        'is_us': 'US Origin',
        'is_percentage_voting': 'Percentage Voting Era',
        'n_remaining': 'Contestants Remaining',
        'pro_seasons_prior': 'Pro Experience',
        'pro_top3_rate': 'Pro Win Rate',
        'avg_score_zscore': 'Dance Quality',
        'industry_group': 'Industry',
        'pro_group': 'Pro Dancer',
    }
    df['label'] = df['feature'].map(label_map).fillna(df['feature'])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    y_pos = np.arange(len(df))
    bar_height = 0.35
    
    ax.barh(y_pos - bar_height/2, df['judges_shap_importance'], bar_height,
           label='Judges Model', color=COLORS['judges'], alpha=0.85)
    ax.barh(y_pos + bar_height/2, df['fan_shap_importance'], bar_height,
           label='Fan Model', color=COLORS['fans'], alpha=0.85)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df['label'])
    ax.set_xlabel('Mean |SHAP Value|', fontsize=12)
    ax.set_title('SHAP Feature Importance: Judges vs Fans', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    
    fig.tight_layout()
    save_figure(fig, out_dir, 'fig8_shap_importance', formats)
    plt.close(fig)



def plot_industry_preference_heatmap(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 11: Industry preference heatmap - judges vs fans for each industry.
    """
    judges_or = data.get('industry_odds_ratios_judges')
    fan_or = data.get('industry_odds_ratios_fan')
    
    if judges_or is None or fan_or is None:
        return
    
    # Create matrix data
    industries = judges_or['industry'].tolist()
    
    # Create a 2-row heatmap (Judges, Fans) x Industries
    heatmap_data = pd.DataFrame({
        'Industry': industries,
        'Judges': judges_or['odds_ratio'].values,
        'Fans': fan_or['odds_ratio'].values
    }).set_index('Industry').T
    
    # Log transform for better visualization
    heatmap_log = np.log2(heatmap_data)
    
    fig, ax = plt.subplots(figsize=(14, 4))
    
    sns.heatmap(heatmap_log, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
               cbar_kws={'label': 'log(Odds Ratio)'}, linewidths=0.5, ax=ax)
    
    ax.set_title('Industry Preferences: Judges vs Fans\n(log Odds Ratio, 0 = neutral, + = advantage)',
                fontsize=13, fontweight='bold')
    ax.set_ylabel('')
    plt.xticks(rotation=45, ha='right')
    
    fig.tight_layout()
    save_figure(fig, out_dir, 'fig11_industry_heatmap', formats)
    plt.close(fig)

def plot_ols_all_coefficients_heatmap(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 13: All OLS coefficients heatmap - comprehensive view.
    """
    if 'ols_results' not in data:
        return
    
    df = data['ols_results'].copy()
    
    # Filter out const and very long variable names
    df = df[~df['variable'].str.contains('const|season_fe|week_fe', na=False)]
    df = df.dropna(subset=['judges_coef', 'fan_coef'])
    
    if df.empty:
        return
    
    # Create matrix
    coef_matrix = pd.DataFrame({
        'Judges': df.set_index('variable')['judges_coef'],
        'Fans': df.set_index('variable')['fan_coef'],
        'Difference': df.set_index('variable')['diff']
    })
    
    # Sort by absolute difference
    coef_matrix['abs_diff'] = coef_matrix['Difference'].abs()
    coef_matrix = coef_matrix.sort_values('abs_diff', ascending=False).head(20)
    coef_matrix = coef_matrix.drop('abs_diff', axis=1)
    
    # Transpose the matrix to make it horizontal
    coef_matrix_T = coef_matrix.T
    
    fig, ax = plt.subplots(figsize=(14, 5))
    
    sns.heatmap(coef_matrix_T, annot=True, fmt='.3f', cmap='RdBu_r', center=0,
               linewidths=0.5, cbar_kws={'label': 'Coefficient'}, ax=ax)
    
    ax.set_title('OLS Coefficients: Judges, Fans, and Difference', fontsize=13, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    
    fig.tight_layout()
    save_figure(fig, out_dir, 'fig13_ols_coefficients_heatmap', formats)
    plt.close(fig)


def plot_industry_bar_comparison(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 14: Industry effects bar comparison - side by side.
    """
    judges_or = data.get('industry_odds_ratios_judges')
    fan_or = data.get('industry_odds_ratios_fan')
    
    if judges_or is None or fan_or is None:
        return
    
    # Merge data
    merged = judges_or.merge(fan_or, on='industry', suffixes=('_j', '_f'))
    merged = merged.sort_values('odds_ratio_j', ascending=False)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    
    y_pos = np.arange(len(merged))
    
    # Judges panel
    colors_j = [COLORS['positive'] if o > 1 else COLORS['negative'] for o in merged['odds_ratio_j']]
    axes[0].barh(y_pos, merged['odds_ratio_j'] - 1, color=colors_j, alpha=0.8, height=0.7)
    axes[0].axvline(0, color='black', linewidth=1.5)
    axes[0].set_xlabel('Odds Ratio - 1 (0 = neutral)')
    axes[0].set_title('JUDGES: Industry Effects', fontweight='bold', fontsize=12, color=COLORS['judges'])
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(merged['industry'])
    
    # Fan panel
    colors_f = [COLORS['positive'] if o > 1 else COLORS['negative'] for o in merged['odds_ratio_f']]
    axes[1].barh(y_pos, merged['odds_ratio_f'] - 1, color=colors_f, alpha=0.8, height=0.7)
    axes[1].axvline(0, color='black', linewidth=1.5)
    axes[1].set_xlabel('Odds Ratio - 1 (0 = neutral)')
    axes[1].set_title('FANS: Industry Effects', fontweight='bold', fontsize=12, color=COLORS['fans'])
    
    fig.suptitle('Comparing Industry Effects: Judges vs Fans\n(Green = advantage, Coral = disadvantage)',
                fontsize=14, fontweight='bold', y=1.02)
    
    fig.tight_layout()
    save_figure(fig, out_dir, 'fig14_industry_comparison', formats)
    plt.close(fig)


def plot_correlation_matrix(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 15: Enhanced correlation matrix of key model features.
    """
    merged_data = data.get('merged_data')
    
    if merged_data is None:
        return
    
    # Select numeric columns relevant to Task 3
    cols = ['celebrity_age_during_season', 'active_weeks', 'placement', 
            'judges_percent', 'avg_score_zscore', 'week']
    
    available_cols = [c for c in cols if c in merged_data.columns]
    
    if len(available_cols) < 3:
        return
    
    df = merged_data[available_cols].copy()
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.dropna()
    
    if df.empty:
        return
    
    corr_matrix = df.corr()
    
    # Create readable labels
    label_map = {
        'celebrity_age_during_season': 'Age',
        'active_weeks': 'Active Weeks',
        'placement': 'Final Placement',
        'judges_percent': 'Judges Score %',
        'avg_score_zscore': 'Avg Score (Z)',
        'week': 'Week'
    }
    corr_matrix.index = [label_map.get(c, c) for c in corr_matrix.index]
    corr_matrix.columns = [label_map.get(c, c) for c in corr_matrix.columns]
    
    # Create figure with custom styling
    fig, ax = plt.subplots(figsize=(10, 9))
    
    # Create custom colormap - elegant blue-white-red gradient
    from matplotlib.colors import LinearSegmentedColormap
    colors_custom = ['#2166AC', '#4393C3', '#92C5DE', '#D1E5F0', '#FAFAFA',
                     '#FDDBC7', '#F4A582', '#D6604D', '#B2182B']
    custom_cmap = LinearSegmentedColormap.from_list('elegant_corr', colors_custom, N=256)
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    
    # Plot heatmap with enhanced styling
    heatmap = sns.heatmap(
        corr_matrix, 
        mask=mask, 
        annot=True, 
        fmt='.2f', 
        cmap=custom_cmap,
        center=0, 
        square=True, 
        linewidths=2,
        linecolor='white',
        cbar_kws={
            'shrink': 0.75, 
            'label': 'Pearson Correlation',
            'aspect': 30,
            'pad': 0.02
        }, 
        ax=ax,
        annot_kws={
            'fontsize': 13, 
            'fontweight': 'bold',
            'color': 'white'
        },
        vmin=-1,
        vmax=1
    )
    
    # Improve annotation colors based on value
    for text in ax.texts:
        t = float(text.get_text())
        if abs(t) < 0.4:
            text.set_color('#333333')
        else:
            text.set_color('white')
    
    # Style the colorbar
    cbar = heatmap.collections[0].colorbar
    cbar.ax.tick_params(labelsize=11)
    cbar.ax.set_ylabel('Pearson Correlation', fontsize=12, fontweight='bold', 
                       labelpad=15, rotation=270)
    
    # Rotate x-axis labels
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=12, fontweight='bold')
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=12, fontweight='bold')
    
    # Enhanced title with subtitle
    ax.set_title('Feature Correlation Matrix\n', fontsize=16, fontweight='bold', pad=20)
    ax.text(0.5, 1.02, 'Key Variables in DWTS Competition Analysis', 
            transform=ax.transAxes, fontsize=11, color='#666666', 
            ha='center', style='italic')
    
    # Add subtle border around the heatmap
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(2)
        spine.set_color('#CCCCCC')
    
    fig.tight_layout()
    save_figure(fig, out_dir, 'fig15_correlation_matrix', formats)
    plt.close(fig)

# ============================================================================
# Main Function
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Generate Task 3 visualizations')
    parser.add_argument('--project-dir', type=str, default='2026_MCM_C',
                       help='Project directory path')
    parser.add_argument('--formats', type=str, default='png',
                       help='Output formats (comma-separated)')
    args = parser.parse_args()
    
    # Set up paths
    project_dir = Path(args.project_dir)
    processed_dir = project_dir / 'data' / 'processed'
    out_dir = project_dir / 'figs' / 'task3'
    formats = args.formats.split(',')
    
    print("=" * 60)
    print("Task 3 Visualization Generator")
    print("=" * 60)
    print(f"Project directory: {project_dir}")
    print(f"Output directory: {out_dir}")
    print(f"Output formats: {formats}")
    print()
    
    # Set style
    set_research_style()
    
    # Load data
    print("[1/3] Loading Task 3 data...")
    data = load_task3_data(processed_dir)
    print(f"  Loaded {len(data)} data files")
    
    # Generate visualizations
    print("\n[2/3] Generating visualizations...")
    
    visualization_functions = [
        ('Industry odds ratios', plot_industry_odds_ratios),
        ('ML model comparison', plot_ml_model_comparison),
        ('ML model radar chart', plot_ml_model_radar_chart),
        ('ML model performance panels', plot_ml_model_performance_panels),
        ('ML model bar + radar', plot_ml_model_bar_radar),
        ('Feature importance comparison', plot_feature_importance_comparison),
        ('SHAP importance', plot_shap_importance),
        ('Industry preference heatmap', plot_industry_preference_heatmap),
        ('OLS coefficients heatmap', plot_ols_all_coefficients_heatmap),
        ('Industry bar comparison', plot_industry_bar_comparison),
        ('Correlation matrix', plot_correlation_matrix),
        ('ML model performance detailed', plot_ml_model_performance_detailed),
        ('Model coefficient comparison', plot_model_coefficient_comparison),
    ]
    
    for name, func in visualization_functions:
        try:
            func(data, out_dir, formats)
        except Exception as e:
            print(f"  Warning: Failed to generate {name}: {e}")
    
    print("\n[3/3] Complete!")
    print(f"\nOutput saved to: {out_dir}")
    print(f"Total figures generated: {len(list(out_dir.glob('*.png')))}")
    
    return data


if __name__ == '__main__':
    data = main()
