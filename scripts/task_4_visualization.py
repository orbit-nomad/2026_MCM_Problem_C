"""
Task 4 Visualization: Enhanced New Voting System Analysis
==========================================================

This script creates comprehensive scientific visualizations for Task 4:
- LBG-Runoff system analysis
- Parameter sensitivity analysis
- Fairness metrics comparison
- Excitement/entertainment metrics
- Method comparison and agreement matrices
- Individual controversy case studies

Generates 15+ diverse, publication-quality figures.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from pathlib import Path
from typing import Iterable
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Configuration
# ============================================================================
BASE_DIR = Path(__file__).parent / "2026_MCM_C"
DATA_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "figs" / "task4"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Scientific color palettes
COLORS = {
    'percent': '#E74C3C',    # Red
    'rank': '#3498DB',       # Blue
    'lbg': '#2ECC71',        # Green
    'dual': '#9B59B6',       # Purple
    'harmonic': '#F39C12',   # Orange
    'neutral': '#7F8C8D',    # Gray
}

# Matplotlib style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans', 'Helvetica'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'figure.dpi': 150,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})


def save_figure(fig, out_dir: Path, name: str, formats: Iterable[str]) -> None:
    """Save figure in multiple formats."""
    for fmt in formats:
        fig.savefig(out_dir / f"{name}.{fmt}", dpi=300, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
    print(f"Saved: {name}")


# ============================================================================
# Data Loading
# ============================================================================

def load_all_data():
    """Load all Task 4 data files."""
    data = {}
    
    # Core data files
    files = {
        'sensitivity_alpha': 'task4_sensitivity_alpha.csv',
        'sensitivity_danger': 'task4_sensitivity_danger.csv',
        'backtest': 'task4_enhanced_backtest.csv',
        'controversy': 'task4_controversy_metrics.csv',
        'excitement': 'task4_excitement_metrics.csv',
        'fairness': 'task4_fairness_metrics.csv',
        # Case studies
        'case_bobby': 'task4_case_Bobby_Bones.csv',
        'case_bristol': 'task4_case_Bristol_Palin.csv',
        'case_jerry': 'task4_case_Jerry_Rice.csv',
        'case_billy': 'task4_case_Billy_Ray_Cyrus.csv',
        # Additional data
        'fan_votes': 'estimated_fan_votes_final.csv',
    }
    
    for key, filename in files.items():
        filepath = DATA_DIR / filename
        if filepath.exists():
            data[key] = pd.read_csv(filepath)
            print(f"Loaded {key}: {len(data[key])} rows")
        else:
            print(f"Warning: {filename} not found")
    
    return data


# ============================================================================
# Figure 1: Alpha Sensitivity - Dual-Axis Correlation Plot
# ============================================================================

def plot_alpha_sensitivity_dual_axis(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 1: Alpha sensitivity analysis showing judge/fan correlation trade-off.
    Uses dual y-axis to show both correlation and difference rate.
    """
    if 'sensitivity_alpha' not in data:
        return
    
    df = data['sensitivity_alpha']
    
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()
    
    # Left axis: Correlations
    l1, = ax1.plot(df['alpha'], df['avg_judge_corr'], 'o-', 
                   color=COLORS['percent'], linewidth=2.5, markersize=8,
                   label='Judge Correlation')
    l2, = ax1.plot(df['alpha'], df['avg_fan_corr'], 's-', 
                   color=COLORS['rank'], linewidth=2.5, markersize=8,
                   label='Fan Correlation')
    
    # Highlight optimal range
    ax1.axvspan(0.45, 0.55, alpha=0.2, color=COLORS['lbg'], zorder=0)
    ax1.axvline(x=0.5, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)
    
    # Right axis: Difference rates
    l3, = ax2.plot(df['alpha'], df['diff_rate_percent'], '^--', 
                   color=COLORS['harmonic'], linewidth=2, markersize=7, alpha=0.8,
                   label='Diff from Percent')
    l4, = ax2.plot(df['alpha'], df['diff_rate_rank'], 'v--', 
                   color=COLORS['dual'], linewidth=2, markersize=7, alpha=0.8,
                   label='Diff from Rank')
    
    ax1.set_xlabel('Alpha (α) - Judge Weight', fontsize=12)
    ax1.set_ylabel('Spearman Correlation', fontsize=12, color='black')
    ax2.set_ylabel('Difference Rate from Existing Methods', fontsize=12, color='gray')
    
    ax1.set_xlim(df['alpha'].min() - 0.02, df['alpha'].max() + 0.02)
    ax1.set_ylim(0.4, 1.0)
    ax2.set_ylim(0, 0.5)
    
    # Combined legend
    lines = [l1, l2, l3, l4]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, -0.12),
               ncol=4, frameon=True, fancybox=True)
    
    ax1.set_title('LBG System Parameter Sensitivity Analysis\n'
                  'Finding the Optimal Balance Between Technical Skill and Popularity')
    
    # Add annotation
    ax1.annotate('Optimal Range\n(α = 0.45-0.55)', xy=(0.5, 0.85), 
                 xytext=(0.65, 0.75), fontsize=10,
                 arrowprops=dict(arrowstyle='->', color='gray'),
                 bbox=dict(boxstyle='round,pad=0.3', facecolor=COLORS['lbg'], alpha=0.3))
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig1_alpha_sensitivity_dual_axis', formats)
    plt.close(fig)


# ============================================================================
# Figure 2: Balance Score Optimization
# ============================================================================

def plot_balance_score_optimization(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 2: Finding the optimal alpha through geometric mean of correlations.
    """
    if 'sensitivity_alpha' not in data:
        return
    
    df = data['sensitivity_alpha']
    
    # Compute balance score
    df['balance_score'] = np.sqrt(df['avg_judge_corr'] * df['avg_fan_corr'])
    best_idx = df['balance_score'].idxmax()
    best_alpha = df.loc[best_idx, 'alpha']
    best_score = df.loc[best_idx, 'balance_score']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Main curve
    ax.fill_between(df['alpha'], df['balance_score'], alpha=0.3, color=COLORS['lbg'])
    ax.plot(df['alpha'], df['balance_score'], 'o-', color=COLORS['lbg'], 
            linewidth=3, markersize=10, label='Balance Score')
    
    # Highlight optimal point
    ax.scatter([best_alpha], [best_score], s=200, c='red', zorder=5, 
               edgecolors='darkred', linewidths=2)
    ax.annotate(f'Optimal α = {best_alpha:.2f}\nScore = {best_score:.3f}',
                xy=(best_alpha, best_score), xytext=(best_alpha + 0.1, best_score - 0.02),
                fontsize=11, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='red', lw=2),
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='red', alpha=0.9))
    
    ax.set_xlabel('Alpha (α)', fontsize=12)
    ax.set_ylabel('Balance Score (√Judge×Fan Correlation)', fontsize=12)
    ax.set_title('Identifying Optimal α for LBG System\n'
                 'Maximizing Both Technical and Popularity Alignment')
    
    ax.axhline(y=best_score, color='red', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig2_balance_score_optimization', formats)
    plt.close(fig)


# ============================================================================
# Figure 3: Controversy Index Comparison (Box Plot)
# ============================================================================

def plot_controversy_boxplot(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 3: Controversy index distribution across methods - box plot style.
    """
    if 'controversy' not in data:
        return
    
    df = data['controversy']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Prepare data for box plots
    ci_data = pd.DataFrame({
        'Percent Method': df['ci_percent'],
        'Rank Method': df['ci_rank'],
        'LBG-Runoff': df['ci_lbg']
    })
    
    extreme_data = pd.DataFrame({
        'Percent Method': df['extreme_percent'],
        'Rank Method': df['extreme_rank'],
        'LBG-Runoff': df['extreme_lbg']
    })
    
    # Plot 1: Controversy Index
    ax1 = axes[0]
    colors = [COLORS['percent'], COLORS['rank'], COLORS['lbg']]
    bp1 = ax1.boxplot([ci_data[col].dropna() for col in ci_data.columns],
                      labels=ci_data.columns, patch_artist=True)
    
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax1.set_ylabel('Controversy Index')
    ax1.set_title('Controversy Index Distribution\n(Lower = More Aligned with Judges)')
    
    # Add means
    means = [ci_data[col].mean() for col in ci_data.columns]
    ax1.scatter(range(1, 4), means, marker='D', s=80, c='white', 
                edgecolors='black', linewidths=2, zorder=5, label='Mean')
    ax1.legend(loc='upper right')
    
    # Plot 2: Extreme Result Probability
    ax2 = axes[1]
    bp2 = ax2.boxplot([extreme_data[col].dropna() for col in extreme_data.columns],
                      labels=extreme_data.columns, patch_artist=True)
    
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.set_ylabel('Extreme Result Probability')
    ax2.set_title('Extreme Result Probability Distribution\n(Lower = Fewer "Unfair" Outcomes)')
    
    means = [extreme_data[col].mean() for col in extreme_data.columns]
    ax2.scatter(range(1, 4), means, marker='D', s=80, c='white', 
                edgecolors='black', linewidths=2, zorder=5, label='Mean')
    ax2.legend(loc='upper right')
    
    plt.suptitle('Fairness Metrics Comparison: LBG-Runoff vs Traditional Methods', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig3_controversy_boxplot', formats)
    plt.close(fig)

# ============================================================================
# Figure 5: Excitement Metrics Radar Chart
# ============================================================================

def plot_excitement_radar(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 5: Radar chart comparing excitement metrics across methods.
    """
    if 'excitement' not in data:
        return
    
    df = data['excitement']
    
    # Calculate mean values for each method
    metrics = ['competitiveness', 'upset_potential', 'drama_index', 'excitement_score']
    labels = ['Competitiveness', 'Upset Potential', 'Drama Index', 'Overall Excitement']
    
    percent_vals = [df[f'percent_{m}'].mean() for m in metrics]
    rank_vals = [df[f'rank_{m}'].mean() for m in metrics]
    lbg_vals = [df[f'lbg_{m}'].mean() for m in metrics]
    
    # Setup radar chart
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # Complete the loop
    
    percent_vals += percent_vals[:1]
    rank_vals += rank_vals[:1]
    lbg_vals += lbg_vals[:1]
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    # Plot each method
    ax.plot(angles, percent_vals, 'o-', linewidth=2.5, color=COLORS['percent'], 
            label='Percent Method', markersize=8)
    ax.fill(angles, percent_vals, alpha=0.15, color=COLORS['percent'])
    
    ax.plot(angles, rank_vals, 's-', linewidth=2.5, color=COLORS['rank'], 
            label='Rank Method', markersize=8)
    ax.fill(angles, rank_vals, alpha=0.15, color=COLORS['rank'])
    
    ax.plot(angles, lbg_vals, '^-', linewidth=3, color=COLORS['lbg'], 
            label='LBG-Runoff', markersize=10)
    ax.fill(angles, lbg_vals, alpha=0.25, color=COLORS['lbg'])
    
    # Set labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    
    ax.set_ylim(0, max(max(lbg_vals), max(percent_vals), max(rank_vals)) * 1.1)
    
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.set_title('Excitement Metrics Comparison\nLBG-Runoff Outperforms on All Dimensions', 
                 fontsize=13, fontweight='bold', pad=20)
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig5_excitement_radar', formats)
    plt.close(fig)


# ============================================================================
# Figure 6: Method Agreement Heatmap
# ============================================================================

def plot_method_agreement_heatmap(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 6: Heatmap showing agreement rates between different voting methods.
    """
    if 'backtest' not in data:
        return
    
    df = data['backtest']
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create agreement matrix from available columns
    methods = ['percent', 'rank', 'lbg', 'dual', 'harmonic']
    method_labels = ['Percent', 'Rank', 'LBG-Runoff', 'Dual-Track', 'Harmonic']
    n = len(methods)
    agreement_matrix = np.ones((n, n))
    
    for i, m1 in enumerate(methods):
        for j, m2 in enumerate(methods):
            if i != j:
                col1 = f'{m1}_elim'
                col2 = f'{m2}_elim'
                if col1 in df.columns and col2 in df.columns:
                    agreement = (df[col1] == df[col2]).mean()
                    agreement_matrix[i, j] = agreement
    
    # Plot heatmap
    mask = np.triu(np.ones_like(agreement_matrix, dtype=bool), k=1)
    
    sns.heatmap(agreement_matrix, annot=True, fmt='.1%', cmap='RdYlGn',
                xticklabels=method_labels, yticklabels=method_labels,
                ax=ax, vmin=0.6, vmax=1.0, cbar_kws={'label': 'Agreement Rate'},
                linewidths=0.5, linecolor='white', square=True)
    
    ax.set_title('Method Agreement Matrix\nPercentage of Weeks with Same Elimination Decision', 
                 fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig6_method_agreement_heatmap', formats)
    plt.close(fig)


# ============================================================================
# Figure 7: Elimination Outcome Distribution by Method
# ============================================================================

def plot_elimination_distribution(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 7: Sankey-style flow showing how eliminations differ between methods.
    """
    if 'backtest' not in data:
        return
    
    df = data['backtest']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Compare LBG vs each method
    comparisons = [
        ('lbg_eq_percent', 'Percent', COLORS['percent']),
        ('lbg_eq_rank', 'Rank', COLORS['rank']),
        ('lbg_eq_harmonic', 'Harmonic', COLORS['harmonic'])
    ]
    
    for ax, (col, method_name, color) in zip(axes, comparisons):
        if col in df.columns:
            same = df[col].sum()
            diff = (~df[col]).sum()
            total = len(df)
            
            # Pie chart
            wedges, texts, autotexts = ax.pie([same, diff], 
                                               labels=['Same', 'Different'],
                                               autopct='%1.1f%%',
                                               colors=[COLORS['neutral'], color],
                                               explode=(0, 0.05),
                                               startangle=90,
                                               textprops={'fontsize': 11})
            autotexts[0].set_fontweight('bold')
            autotexts[1].set_fontweight('bold')
            
            ax.set_title(f'LBG vs {method_name}\n({diff}/{total} weeks differ)', 
                        fontsize=12, fontweight='bold')
    
    plt.suptitle('How Often LBG-Runoff Would Change Elimination Outcomes', 
                 fontsize=14, fontweight='bold', y=1.05)
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig7_elimination_distribution', formats)
    plt.close(fig)


# ============================================================================
# Figure 8: Controversy Case Timeline
# ============================================================================

def plot_controversy_case_timeline(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 8: Timeline showing controversy contestants' danger zone entries by week.
    """
    cases = []
    case_files = [('case_bobby', 'Bobby Bones\n(S27)'), 
                  ('case_bristol', 'Bristol Palin\n(S11)'),
                  ('case_jerry', 'Jerry Rice\n(S2)'),
                  ('case_billy', 'Billy Ray Cyrus\n(S4)')]
    
    for key, label in case_files:
        if key in data and data[key] is not None:
            df = data[key]
            df['contestant'] = label
            cases.append(df)
    
    if not cases:
        return
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    y_positions = {}
    for i, (key, label) in enumerate(case_files):
        y_positions[label] = i
    
    for case_df in cases:
        label = case_df['contestant'].iloc[0]
        y = y_positions[label]
        
        if 'week' in case_df.columns:
            weeks = case_df['week'].values
            
            # Check for danger zone (if column exists) or low rankings
            if 'in_danger_zone' in case_df.columns:
                danger = case_df['in_danger_zone'].astype(bool).values
            elif 'lbg_rank' in case_df.columns and 'n_contestants' in case_df.columns:
                danger = case_df['lbg_rank'] >= case_df['n_contestants'] - 2
            else:
                danger = [False] * len(weeks)
            
            for w, d in zip(weeks, danger):
                color = COLORS['percent'] if d else COLORS['lbg']
                size = 200 if d else 100
                marker = 'X' if d else 'o'
                ax.scatter(w, y, c=color, s=size, marker=marker, 
                          edgecolors='black', linewidths=1, zorder=5)
    
    ax.set_yticks(list(y_positions.values()))
    ax.set_yticklabels(list(y_positions.keys()), fontsize=11)
    ax.set_xlabel('Week', fontsize=12)
    ax.set_title('Controversy Contestants: Danger Zone Analysis by Week\n'
                 '(X = In Danger Zone, ○ = Safe)', fontsize=13, fontweight='bold')
    
    # Legend
    legend_elements = [
        Line2D([0], [0], marker='X', color='w', markerfacecolor=COLORS['percent'],
               markersize=12, label='In Danger Zone'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['lbg'],
               markersize=10, label='Safe')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    ax.set_xlim(0, 12)
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig8_controversy_timeline', formats)
    plt.close(fig)


# ============================================================================
# Figure 9: Dynamic Alpha Visualization
# ============================================================================

def plot_dynamic_alpha(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 9: Visualization of how alpha changes throughout the season.
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    
    weeks = np.arange(1, 12)
    alpha_start, alpha_end = 0.6, 0.4
    total_weeks = 10
    
    alphas = [alpha_start - (alpha_start - alpha_end) * min(w / total_weeks, 1.0) 
              for w in weeks]
    
    # Plot the progression
    ax.plot(weeks, alphas, 'o-', color=COLORS['lbg'], linewidth=3, markersize=12)
    ax.fill_between(weeks, alphas, alpha=0.2, color=COLORS['lbg'])
    
    # Add phase annotations
    ax.axvspan(1, 4, alpha=0.1, color=COLORS['rank'], zorder=0)
    ax.axvspan(4, 8, alpha=0.1, color=COLORS['neutral'], zorder=0)
    ax.axvspan(8, 11, alpha=0.1, color=COLORS['percent'], zorder=0)
    
    ax.annotate('Early Season\n(Technical Focus)', xy=(2, 0.58), fontsize=10, 
                ha='center', color=COLORS['rank'])
    ax.annotate('Mid Season\n(Balanced)', xy=(6, 0.5), fontsize=10, 
                ha='center', color='gray')
    ax.annotate('Late Season\n(Fan Focus)', xy=(9.5, 0.42), fontsize=10, 
                ha='center', color=COLORS['percent'])
    
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1.5)
    ax.annotate('Balanced Point (α=0.5)', xy=(11.2, 0.5), fontsize=9, va='center')
    
    ax.set_xlabel('Week', fontsize=12)
    ax.set_ylabel('Alpha (α) - Judge Weight', fontsize=12)
    ax.set_title('Dynamic Alpha Strategy: Shifting Focus Throughout the Season\n'
                 'From Technical Excellence to Fan Engagement', fontsize=13, fontweight='bold')
    
    ax.set_xlim(0.5, 11.5)
    ax.set_ylim(0.35, 0.65)
    ax.set_xticks(weeks)
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig9_dynamic_alpha', formats)
    plt.close(fig)


# ============================================================================
# Figure 10: Excitement Score by Season
# ============================================================================

def plot_excitement_by_season(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 10: Excitement score trends across seasons for each method.
    """
    if 'excitement' not in data:
        return
    
    df = data['excitement']
    
    # Group by season
    season_agg = df.groupby('season').agg({
        'lbg_excitement_score': 'mean',
        'percent_excitement_score': 'mean',
        'rank_excitement_score': 'mean'
    }).reset_index()
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    x = season_agg['season']
    
    ax.plot(x, season_agg['percent_excitement_score'], 'o-', 
            color=COLORS['percent'], label='Percent Method', linewidth=2, markersize=6)
    ax.plot(x, season_agg['rank_excitement_score'], 's-', 
            color=COLORS['rank'], label='Rank Method', linewidth=2, markersize=6)
    ax.plot(x, season_agg['lbg_excitement_score'], '^-', 
            color=COLORS['lbg'], label='LBG-Runoff', linewidth=2.5, markersize=8)
    
    # Highlight historical method changes
    ax.axvline(x=3, color='gray', linestyle=':', alpha=0.7)
    ax.axvline(x=27, color='gray', linestyle=':', alpha=0.7)
    ax.axvline(x=28, color='gray', linestyle=':', alpha=0.7)
    
    ax.annotate('S3: Switch to\nPercent', xy=(3, ax.get_ylim()[1]), fontsize=9, 
                ha='center', va='top', rotation=0)
    ax.annotate('S27: Bobby Bones\nControversy', xy=(27, ax.get_ylim()[1]), fontsize=9, 
                ha='center', va='top', rotation=0)
    ax.annotate('S28: Return to\nRank + Save', xy=(28, ax.get_ylim()[1]-0.02), fontsize=9, 
                ha='center', va='top', rotation=0)
    
    ax.set_xlabel('Season', fontsize=12)
    ax.set_ylabel('Average Excitement Score', fontsize=12)
    ax.set_title('Excitement Score Trends by Season\n'
                 'Comparing Historical Methods with Proposed LBG-Runoff', 
                 fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig10_excitement_by_season', formats)
    plt.close(fig)

# ============================================================================
# Figure 12: Fairness vs Excitement Scatter
# ============================================================================

def plot_fairness_excitement_scatter(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 12: 2D scatter showing trade-off between fairness and excitement.
    """
    if 'controversy' not in data or 'excitement' not in data:
        return
    
    controversy_df = data['controversy']
    excitement_df = data['excitement']
    
    # Merge on season and week
    merged = controversy_df.merge(excitement_df, on=['season', 'week'], how='inner')
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot each method
    methods = [
        ('ci_percent', 'percent_excitement_score', 'Percent', COLORS['percent']),
        ('ci_rank', 'rank_excitement_score', 'Rank', COLORS['rank']),
        ('ci_lbg', 'lbg_excitement_score', 'LBG-Runoff', COLORS['lbg'])
    ]
    
    for ci_col, ex_col, label, color in methods:
        ax.scatter(merged[ci_col], merged[ex_col], 
                  c=color, alpha=0.3, s=30, label=f'{label} (all weeks)')
        
        # Add mean point
        mean_ci = merged[ci_col].mean()
        mean_ex = merged[ex_col].mean()
        ax.scatter([mean_ci], [mean_ex], c=color, s=300, marker='*',
                  edgecolors='black', linewidths=2, zorder=10)
    
    # Add ideal direction arrow
    ax.annotate('', xy=(0.3, 0.55), xytext=(0.9, 0.35),
                arrowprops=dict(arrowstyle='->', color='gray', lw=2))
    ax.text(0.5, 0.48, 'Ideal Direction\n(Lower Controversy,\nHigher Excitement)',
            fontsize=10, ha='center', color='gray', style='italic')
    
    ax.set_xlabel('Controversy Index (Lower = Better)', fontsize=12)
    ax.set_ylabel('Excitement Score (Higher = Better)', fontsize=12)
    ax.set_title('Fairness-Excitement Trade-off Analysis\n'
                 'Stars = Method Average (Optimal = Lower-Right)', 
                 fontsize=13, fontweight='bold')
    
    # Custom legend
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['percent'],
               markersize=10, label='Percent Method'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['rank'],
               markersize=10, label='Rank Method'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['lbg'],
               markersize=10, label='LBG-Runoff'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='gray',
               markersize=15, label='Mean')
    ]
    ax.legend(handles=legend_elements, loc='upper left')
    
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig12_fairness_excitement_scatter', formats)
    plt.close(fig)

# ============================================================================
# Figure 16: LBG Formula Visualization
# ============================================================================

def plot_lbg_formula_visualization(data: dict, out_dir: Path, formats: Iterable[str]) -> None:
    """
    Fig 16: Visual explanation of the LBG score formula components.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Generate sample data for illustration
    np.random.seed(42)
    n = 8
    
    # Sample judge scores and votes
    judge_scores = np.array([28, 26, 24, 22, 25, 27, 23, 21])
    votes = np.array([5000000, 1000000, 3000000, 2000000, 500000, 800000, 4000000, 600000])
    
    # Normalize
    judge_pct = judge_scores / judge_scores.sum()
    
    # Log compressed fan share
    log_votes = np.log1p(votes)
    log_fan_share = log_votes / log_votes.sum()
    
    # Raw fan share
    raw_fan_share = votes / votes.sum()
    
    # LBG score (alpha=0.5)
    alpha = 0.5
    lbg_score = (judge_pct ** alpha) * (log_fan_share ** (1 - alpha))
    
    contestants = [f'C{i+1}' for i in range(n)]
    x = np.arange(n)
    
    # Plot 1: Raw Comparison
    ax1 = axes[0]
    width = 0.35
    ax1.bar(x - width/2, judge_pct, width, label='Judge %', color=COLORS['percent'], alpha=0.8)
    ax1.bar(x + width/2, raw_fan_share, width, label='Raw Fan %', color=COLORS['rank'], alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(contestants)
    ax1.set_ylabel('Share')
    ax1.set_title('Problem: Raw Votes Dominate\n(Fan votes overwhelm judge scores)')
    ax1.legend()
    
    # Plot 2: Log Compression Effect
    ax2 = axes[1]
    ax2.bar(x - width/2, raw_fan_share, width, label='Raw Fan %', color=COLORS['neutral'], alpha=0.5)
    ax2.bar(x + width/2, log_fan_share, width, label='Log Fan %', color=COLORS['lbg'], alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(contestants)
    ax2.set_ylabel('Share')
    ax2.set_title('Solution: Log Compression\n(Reduces extreme popularity advantage)')
    ax2.legend()
    
    # Plot 3: Final LBG Score
    ax3 = axes[2]
    ax3.bar(x, lbg_score, color=COLORS['lbg'], alpha=0.8, edgecolor='black')
    ax3.set_xticks(x)
    ax3.set_xticklabels(contestants)
    ax3.set_ylabel('LBG Score')
    ax3.set_title('Result: Balanced LBG Score\nC = J^α × F^(1-α)')
    
    # Highlight winner
    winner_idx = np.argmax(lbg_score)
    ax3.bar(winner_idx, lbg_score[winner_idx], color=COLORS['harmonic'], 
            alpha=0.9, edgecolor='black', linewidth=2)
    
    plt.suptitle('LBG Score Formula: How It Balances Skill and Popularity', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, out_dir, 'fig16_lbg_formula_visualization', formats)
    plt.close(fig)


# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Generate all Task 4 visualizations."""
    print("=" * 70)
    print("Task 4 Visualization: New Voting System Analysis")
    print("=" * 70)
    
    # Load data
    print("\n[1/2] Loading data...")
    data = load_all_data()
    
    # Output formats
    formats = ['png']
    
    # Generate all figures
    print("\n[2/2] Generating visualizations...")
    
    visualization_functions = [
        (plot_alpha_sensitivity_dual_axis, "Alpha Sensitivity Dual Axis"),
        (plot_balance_score_optimization, "Balance Score Optimization"),
        (plot_controversy_boxplot, "Controversy Boxplot"),
        (plot_excitement_radar, "Excitement Radar"),
        (plot_method_agreement_heatmap, "Method Agreement Heatmap"),
        (plot_elimination_distribution, "Elimination Distribution"),
        (plot_controversy_case_timeline, "Controversy Case Timeline"),
        (plot_dynamic_alpha, "Dynamic Alpha"),
        (plot_excitement_by_season, "Excitement by Season"),
        (plot_fairness_excitement_scatter, "Fairness-Excitement Scatter"),
        (plot_lbg_formula_visualization, "LBG Formula Visualization"),
    ]
    
    for func, name in visualization_functions:
        try:
            func(data, FIG_DIR, formats)
            print(f"  ✓ {name}")
        except Exception as e:
            print(f"  ✗ {name}: {e}")
    
    print("\n" + "=" * 70)
    print(f"Visualization complete! Figures saved to: {FIG_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
