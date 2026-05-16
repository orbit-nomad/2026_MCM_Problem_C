"""
Task 2 Visualization: Comprehensive Scientific Visualizations for Voting Method Analysis
Generates multiple professional-quality figures for academic research paper
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# Configuration
# ============================================================================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Color palette for scientific figures
COLORS = {
    'percent': '#2E86AB',  # Blue
    'rank': '#E94F37',     # Red  
    'save': '#44AF69',     # Green
    'fan': '#F18F01',      # Orange
    'judge': '#6B2D5C',    # Purple
    'neutral': '#6C757D',  # Gray
}

BASE_DIR = Path(__file__).parent / '2026_MCM_C'
DATA_DIR = BASE_DIR / 'data' / 'processed'
FIG_DIR = BASE_DIR / 'figs' / 'task2'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# Data Loading
# ============================================================================
def load_all_data():
    """Load all relevant data files for visualization"""
    data = {}
    
    # Season metrics
    data['season_metrics'] = pd.read_csv(DATA_DIR / 'task2_season_summary.csv')
    
    # Full analysis data
    data['full_analysis'] = pd.read_csv(DATA_DIR / 'task2_full_analysis.csv')
    
    # Judges save simulation
    data['judges_save'] = pd.read_csv(DATA_DIR / 'task2_judges_save_simulation.csv')
    
    # Monte Carlo results for controversy cases
    mc_files = {
        'Jerry Rice': 'task2_mc_results_Jerry_Rice.csv',
        'Billy Ray Cyrus': 'task2_mc_results_Billy_Ray_Cyrus.csv',
        'Bristol Palin': 'task2_mc_results_Bristol_Palin.csv',
        'Bobby Bones': 'task2_mc_results_Bobby_Bones.csv'
    }
    data['mc_results'] = {}
    for name, file in mc_files.items():
        try:
            data['mc_results'][name] = pd.read_csv(DATA_DIR / file)
        except:
            pass
    
    # Case study data
    case_files = {
        'Jerry Rice': ('task2_case_Jerry_Rice_s2.csv', 2),
        'Billy Ray Cyrus': ('task2_case_Billy_Ray_Cyrus_s4.csv', 4),
        'Bristol Palin': ('task2_case_Bristol_Palin_s11.csv', 11),
        'Bobby Bones': ('task2_case_Bobby_Bones_s27.csv', 27)
    }
    data['cases'] = {}
    for name, (file, season) in case_files.items():
        try:
            data['cases'][name] = (pd.read_csv(DATA_DIR / file), season)
        except:
            pass
    
    # Merged data for detailed analysis
    try:
        data['merged'] = pd.read_csv(DATA_DIR / 'task2_merged_data.csv')
    except:
        data['merged'] = None
    
    return data


# ============================================================================
# Figure 1: Method Disagreement Rate Across Seasons (Heatmap Style)
# ============================================================================
def fig1_disagreement_heatmap(data):
    """Create a heatmap showing method disagreement patterns across seasons"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    metrics = data['season_metrics']
    seasons = metrics['season'].values
    disagree_rate = metrics['disagreement_rate'].values * 100
    
    # Create bar chart with gradient colors based on disagreement rate
    colors = plt.cm.RdYlGn_r(disagree_rate / 100)
    bars = ax.bar(seasons, disagree_rate, color=colors, edgecolor='white', linewidth=0.5)
    
    # Add trend line
    z = np.polyfit(seasons, disagree_rate, 2)
    p = np.poly1d(z)
    x_smooth = np.linspace(seasons.min(), seasons.max(), 100)
    ax.plot(x_smooth, p(x_smooth), 'k--', linewidth=2, alpha=0.7, label='Trend (Quadratic Fit)')
    
    # Mark voting method eras
    ax.axvspan(1, 2.5, alpha=0.1, color='blue', label='Rank Era (S1-2)')
    ax.axvspan(2.5, 27.5, alpha=0.1, color='green', label='Percent Era (S3-27)')
    ax.axvspan(27.5, 34, alpha=0.1, color='orange', label='Rank+Save Era (S28-34)')
    
    # Mean line
    mean_val = disagree_rate.mean()
    ax.axhline(mean_val, color='red', linestyle=':', linewidth=2, alpha=0.8)
    ax.text(34.5, mean_val, f'Mean: {mean_val:.1f}%', va='center', fontsize=10, color='red')
    
    ax.set_xlabel('Season', fontweight='bold')
    ax.set_ylabel('Disagreement Rate (%)', fontweight='bold')
    ax.set_title('Voting Method Disagreement: Rank vs. Percentage Method\nAcross All Seasons', 
                 fontweight='bold', fontsize=14)
    ax.set_xlim(0, 35)
    ax.set_ylim(0, max(disagree_rate) * 1.2)
    ax.legend(loc='upper right', framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig1_disagreement_heatmap.png')
    plt.close()
    print("Figure 1 saved: fig1_disagreement_heatmap.png")


# ============================================================================
# Figure 2: Fan vs Judge Alignment Comparison (Dual Axis)
# ============================================================================
def fig2_alignment_comparison(data):
    """Compare how each method aligns with pure fan/judge decisions"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    metrics = data['season_metrics']
    seasons = metrics['season'].values
    
    # Left: Fan Alignment
    ax1 = axes[0]
    ax1.fill_between(seasons, metrics['percent_fan_align']*100, alpha=0.3, color=COLORS['percent'])
    ax1.fill_between(seasons, metrics['rank_fan_align']*100, alpha=0.3, color=COLORS['rank'])
    ax1.plot(seasons, metrics['percent_fan_align']*100, 'o-', color=COLORS['percent'], 
             label='Percentage Method', linewidth=2, markersize=4)
    ax1.plot(seasons, metrics['rank_fan_align']*100, 's--', color=COLORS['rank'], 
             label='Rank Method', linewidth=2, markersize=4)
    
    ax1.set_xlabel('Season', fontweight='bold')
    ax1.set_ylabel('Alignment with Fan Choice (%)', fontweight='bold')
    ax1.set_title('(a) Alignment with Pure Fan Voting', fontweight='bold')
    ax1.legend(loc='lower right')
    ax1.set_ylim(0, 100)
    
    # Right: Judge Alignment
    ax2 = axes[1]
    ax2.fill_between(seasons, metrics['percent_judge_align']*100, alpha=0.3, color=COLORS['percent'])
    ax2.fill_between(seasons, metrics['rank_judge_align']*100, alpha=0.3, color=COLORS['rank'])
    ax2.plot(seasons, metrics['percent_judge_align']*100, 'o-', color=COLORS['percent'], 
             label='Percentage Method', linewidth=2, markersize=4)
    ax2.plot(seasons, metrics['rank_judge_align']*100, 's--', color=COLORS['rank'], 
             label='Rank Method', linewidth=2, markersize=4)
    
    ax2.set_xlabel('Season', fontweight='bold')
    ax2.set_ylabel('Alignment with Judge Choice (%)', fontweight='bold')
    ax2.set_title('(b) Alignment with Pure Judge Scoring', fontweight='bold')
    ax2.legend(loc='lower right')
    ax2.set_ylim(0, 100)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig2_alignment_comparison.png')
    plt.close()
    print("Figure 2 saved: fig2_alignment_comparison.png")


# ============================================================================
# Figure 3: Method Favoritism Analysis (Box Plot)
# ============================================================================
def fig3_method_favoritism(data):
    """Analyze which method favors fans more using box plots"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    metrics = data['season_metrics']
    
    # Prepare data for box plot
    fan_align_data = [
        metrics['percent_fan_align'].values * 100,
        metrics['rank_fan_align'].values * 100
    ]
    judge_align_data = [
        metrics['percent_judge_align'].values * 100,
        metrics['rank_judge_align'].values * 100
    ]
    
    # Left: Fan alignment box plot
    ax1 = axes[0]
    bp1 = ax1.boxplot(fan_align_data, patch_artist=True, labels=['Percentage', 'Rank'])
    bp1['boxes'][0].set_facecolor(COLORS['percent'])
    bp1['boxes'][1].set_facecolor(COLORS['rank'])
    for box in bp1['boxes']:
        box.set_alpha(0.7)
    
    # Add individual points
    for i, d in enumerate(fan_align_data):
        x = np.random.normal(i+1, 0.04, size=len(d))
        ax1.scatter(x, d, alpha=0.4, s=20, c='black')
    
    ax1.set_ylabel('Fan Alignment Rate (%)', fontweight='bold')
    ax1.set_title('(a) Fan Vote Favoritism', fontweight='bold')
    
    # Statistical test
    t_stat, p_val = stats.ttest_ind(fan_align_data[0], fan_align_data[1])
    ax1.text(0.5, 0.95, f'p-value: {p_val:.4f}', transform=ax1.transAxes, 
             ha='center', fontsize=10, style='italic')
    
    # Right: Judge alignment box plot
    ax2 = axes[1]
    bp2 = ax2.boxplot(judge_align_data, patch_artist=True, labels=['Percentage', 'Rank'])
    bp2['boxes'][0].set_facecolor(COLORS['percent'])
    bp2['boxes'][1].set_facecolor(COLORS['rank'])
    for box in bp2['boxes']:
        box.set_alpha(0.7)
    
    for i, d in enumerate(judge_align_data):
        x = np.random.normal(i+1, 0.04, size=len(d))
        ax2.scatter(x, d, alpha=0.4, s=20, c='black')
    
    ax2.set_ylabel('Judge Alignment Rate (%)', fontweight='bold')
    ax2.set_title('(b) Judge Score Favoritism', fontweight='bold')
    
    t_stat2, p_val2 = stats.ttest_ind(judge_align_data[0], judge_align_data[1])
    ax2.text(0.5, 0.95, f'p-value: {p_val2:.4f}', transform=ax2.transAxes, 
             ha='center', fontsize=10, style='italic')
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig3_method_favoritism.png')
    plt.close()
    print("Figure 3 saved: fig3_method_favoritism.png")


# ============================================================================
# Figure 4: Controversy Cases - Consolidated Radar Chart
# ============================================================================
def fig4_controversy_radar(data):
    """Create a single radar chart comparing all controversy cases"""
    cases = data['cases']
    mc_results = data['mc_results']
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    case_info = {
        'Jerry Rice': ('Season 2', 'Runner-up'),
        'Billy Ray Cyrus': ('Season 4', '5th place'),
        'Bristol Palin': ('Season 11', '3rd place'),
        'Bobby Bones': ('Season 27', 'Winner')
    }
    
    # Distinct colors for each case
    case_colors = {
        'Jerry Rice': '#E74C3C',       # Red
        'Billy Ray Cyrus': '#3498DB',  # Blue
        'Bristol Palin': '#2ECC71',    # Green
        'Bobby Bones': '#9B59B6'       # Purple
    }
    
    # Metrics for radar
    categories = ['Avg Judge\nRank', 'Avg Fan\nRank', 'Risk\n(Percent)', 
                 'Risk\n(Rank)', 'Risk\n(Save)']
    num_vars = len(categories)
    
    # Compute angles
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # Close the polygon
    
    # Plot each case
    legend_handles = []
    for name, (season_text, result) in case_info.items():
        if name in cases and name in mc_results:
            case_df, _ = cases[name]
            mc_df = mc_results[name]
            
            # Get judge rank
            if 'judge_rank' in case_df.columns:
                avg_judge_rank = case_df['judge_rank'].mean()
            else:
                avg_judge_rank = 5
            
            # Get fan rank
            if 'fan_rank' in case_df.columns:
                avg_fan_rank = case_df['fan_rank'].mean()
            else:
                avg_fan_rank = 3
            
            # Normalize values to 0-1 scale
            values = [
                avg_judge_rank / 12,  # Normalize to typical max
                avg_fan_rank / 12,
                mc_df['prob_elim_percent'].mean() if 'prob_elim_percent' in mc_df.columns else 0.3,
                mc_df['prob_elim_rank'].mean() if 'prob_elim_rank' in mc_df.columns else 0.3,
                mc_df['prob_elim_save'].mean() if 'prob_elim_save' in mc_df.columns else 0.3
            ]
            values = [min(v, 1) for v in values]  # Cap at 1
            values += values[:1]  # Close the polygon
            
            color = case_colors[name]
            
            # Fill area
            ax.fill(angles, values, alpha=0.15, color=color)
            
            # Plot line with markers
            line, = ax.plot(angles, values, 'o-', linewidth=2.5, markersize=8, 
                           color=color, label=f'{name} ({season_text}, {result})')
            legend_handles.append(line)
    
    # Configure the chart
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=11, fontweight='bold')
    ax.set_ylim(0, 1)
    
    # Add grid circles with labels
    ax.set_rticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], size=9, color='gray')
    
    # Style the grid
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.spines['polar'].set_visible(True)
    ax.spines['polar'].set_color('gray')
    ax.spines['polar'].set_linewidth(1)
    
    # Title and legend
    ax.set_title('Controversy Case Analysis: Risk Profile Comparison\n', 
                 fontweight='bold', fontsize=14, pad=20)
    
    # Place legend outside the radar
    ax.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(1.05, 1.0),
              fontsize=10, framealpha=0.9, title='Contestants', title_fontsize=11)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig4_controversy_radar.png', bbox_inches='tight')
    plt.close()
    print("Figure 4 saved: fig4_controversy_radar.png")


# ============================================================================
# Figure 5: Monte Carlo Elimination Risk - Consolidated View
# ============================================================================
def fig5_mc_elimination_risk(data):
    """Show elimination risk evolution for all controversy cases in consolidated view"""
    mc_results = data['mc_results']
    
    # Create 3 subplots: one for each method
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    case_colors = {
        'Jerry Rice': '#E74C3C',        # Red
        'Billy Ray Cyrus': '#3498DB',   # Blue
        'Bristol Palin': '#2ECC71',     # Green
        'Bobby Bones': '#9B59B6'        # Purple
    }
    
    case_markers = {
        'Jerry Rice': 'o',
        'Billy Ray Cyrus': 's',
        'Bristol Palin': '^',
        'Bobby Bones': 'D'
    }
    
    case_labels = {
        'Jerry Rice': 'Jerry Rice (S2)',
        'Billy Ray Cyrus': 'Billy Ray Cyrus (S4)',
        'Bristol Palin': 'Bristol Palin (S11)',
        'Bobby Bones': 'Bobby Bones (S27)'
    }
    
    methods = [
        ('prob_elim_percent', 'Percentage Method', COLORS['percent']),
        ('prob_elim_rank', 'Rank Method', COLORS['rank']),
        ('prob_elim_save', 'Rank + Judges Save', COLORS['save'])
    ]
    
    for ax_idx, (col_name, method_name, method_color) in enumerate(methods):
        ax = axes[ax_idx]
        
        for name, mc_df in mc_results.items():
            if mc_df is None or len(mc_df) == 0:
                continue
            
            if col_name not in mc_df.columns:
                continue
                
            weeks = mc_df['week'].values
            values = mc_df[col_name].values
            
            color = case_colors.get(name, 'gray')
            marker = case_markers.get(name, 'o')
            label = case_labels.get(name, name)
            
            ax.plot(weeks, values, f'{marker}-', color=color, 
                   label=label, linewidth=2.5, markersize=8, alpha=0.9)
        
        # Add high risk zone
        ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5, linewidth=1.5)
        ax.fill_between([0, 12], 0.5, 1, alpha=0.08, color='red')
        ax.text(11.5, 0.75, 'High\nRisk', fontsize=9, color='red', alpha=0.7, ha='right')
        
        # Styling
        ax.set_xlabel('Week', fontweight='bold', fontsize=11)
        ax.set_ylabel('Elimination Probability', fontweight='bold', fontsize=11)
        ax.set_title(f'{method_name}', fontweight='bold', fontsize=13, 
                    color=method_color, pad=10)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(0, 12)
        ax.grid(True, alpha=0.3)
        
        # Add legend only to first subplot
        if ax_idx == 0:
            ax.legend(loc='upper left', framealpha=0.9, fontsize=9)
    
    plt.suptitle('Monte Carlo Simulation: Elimination Risk by Voting Method\n(1000 simulations, 5% vote uncertainty)', 
                 fontweight='bold', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig5_mc_elimination_risk.png', bbox_inches='tight')
    plt.close()
    print("Figure 5 saved: fig5_mc_elimination_risk.png")


# ============================================================================
# Figure 6: Judges Save Impact Analysis
# ============================================================================
def fig6_judges_save_impact(data):
    """Analyze the impact of judges' save mechanism"""
    save_df = data['judges_save']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Plot 1: Outcome changes by season
    ax1 = axes[0]
    if 'save_changes_outcome' in save_df.columns:
        season_changes = save_df.groupby('season')['save_changes_outcome'].agg(['sum', 'count'])
        season_changes['rate'] = season_changes['sum'] / season_changes['count'] * 100
        
        bars = ax1.bar(season_changes.index, season_changes['rate'], 
                       color=COLORS['save'], alpha=0.7, edgecolor='white')
        ax1.axhline(season_changes['rate'].mean(), color='red', linestyle='--', 
                    linewidth=2, label=f'Mean: {season_changes["rate"].mean():.1f}%')
        
    ax1.set_xlabel('Season', fontweight='bold')
    ax1.set_ylabel('Outcome Change Rate (%)', fontweight='bold')
    ax1.set_title("(a) Judge's Save Impact by Season", fontweight='bold')
    ax1.legend()
    
    # Plot 2: Overall pie chart
    ax2 = axes[1]
    if 'save_changes_outcome' in save_df.columns:
        total_changes = save_df['save_changes_outcome'].sum()
        total_weeks = len(save_df)
        
        sizes = [total_weeks - total_changes, total_changes]
        labels = ['No Change', 'Outcome Changed']
        colors = ['#95a5a6', COLORS['save']]
        explode = (0, 0.05)
        
        wedges, texts, autotexts = ax2.pie(sizes, explode=explode, labels=labels, 
                                            colors=colors, autopct='%1.1f%%',
                                            shadow=False, startangle=90,
                                            textprops={'fontsize': 11})
        autotexts[1].set_fontweight('bold')
        
    ax2.set_title("(b) Overall Impact Distribution", fontweight='bold')
    
    # Plot 3: Cumulative effect
    ax3 = axes[2]
    if 'save_changes_outcome' in save_df.columns:
        cumsum = save_df.groupby('season')['save_changes_outcome'].sum().cumsum()
        ax3.fill_between(cumsum.index, cumsum.values, alpha=0.4, color=COLORS['save'])
        ax3.plot(cumsum.index, cumsum.values, 'o-', color=COLORS['save'], 
                linewidth=2.5, markersize=6)
        
    ax3.set_xlabel('Season', fontweight='bold')
    ax3.set_ylabel('Cumulative Outcome Changes', fontweight='bold')
    ax3.set_title('(c) Cumulative Effect Over Seasons', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig6_judges_save_impact.png')
    plt.close()
    print("Figure 6 saved: fig6_judges_save_impact.png")


# ============================================================================
# Figure 7: Method Comparison Summary Statistics
# ============================================================================
def fig7_summary_statistics(data):
    """Create a comprehensive summary comparison figure"""
    metrics = data['season_metrics']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Overall alignment comparison
    ax1 = axes[0, 0]
    categories = ['Fan\nAlignment', 'Judge\nAlignment']
    percent_means = [metrics['percent_fan_align'].mean()*100, 
                     metrics['percent_judge_align'].mean()*100]
    rank_means = [metrics['rank_fan_align'].mean()*100, 
                  metrics['rank_judge_align'].mean()*100]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, percent_means, width, label='Percentage', 
                    color=COLORS['percent'], alpha=0.8)
    bars2 = ax1.bar(x + width/2, rank_means, width, label='Rank', 
                    color=COLORS['rank'], alpha=0.8)
    
    ax1.bar_label(bars1, fmt='%.1f%%', padding=3)
    ax1.bar_label(bars2, fmt='%.1f%%', padding=3)
    
    ax1.set_ylabel('Alignment Rate (%)', fontweight='bold')
    ax1.set_title('(a) Average Alignment Rates', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories)
    ax1.legend()
    ax1.set_ylim(0, 100)
    
    # Plot 2: Disagreement distribution
    ax2 = axes[0, 1]
    disagree_rates = metrics['disagreement_rate'].values * 100
    ax2.hist(disagree_rates, bins=10, color=COLORS['neutral'], alpha=0.7, 
             edgecolor='white', linewidth=1.5)
    ax2.axvline(disagree_rates.mean(), color='red', linestyle='--', 
                linewidth=2, label=f'Mean: {disagree_rates.mean():.1f}%')
    ax2.set_xlabel('Disagreement Rate (%)', fontweight='bold')
    ax2.set_ylabel('Frequency (Seasons)', fontweight='bold')
    ax2.set_title('(b) Distribution of Disagreement Rates', fontweight='bold')
    ax2.legend()
    
    # Plot 3: Fan vs Judge preference scatter
    ax3 = axes[1, 0]
    ax3.scatter(metrics['percent_fan_align']*100, metrics['percent_judge_align']*100,
               c=COLORS['percent'], s=80, alpha=0.6, label='Percentage', marker='o')
    ax3.scatter(metrics['rank_fan_align']*100, metrics['rank_judge_align']*100,
               c=COLORS['rank'], s=80, alpha=0.6, label='Rank', marker='s')
    
    # Add diagonal line
    ax3.plot([0, 100], [0, 100], 'k--', alpha=0.3, linewidth=1.5)
    ax3.text(75, 25, 'Fan\nFavoring', fontsize=10, alpha=0.5)
    ax3.text(25, 75, 'Judge\nFavoring', fontsize=10, alpha=0.5)
    
    ax3.set_xlabel('Fan Alignment (%)', fontweight='bold')
    ax3.set_ylabel('Judge Alignment (%)', fontweight='bold')
    ax3.set_title('(c) Fan vs Judge Alignment Trade-off', fontweight='bold')
    ax3.legend()
    ax3.set_xlim(0, 100)
    ax3.set_ylim(0, 100)
    
    # Plot 4: Method recommendation metrics
    ax4 = axes[1, 1]
    metrics_names = ['Fan Align', 'Judge Align', 'Balance\nScore', 'Stability']
    
    # Calculate balance score (closer to 50-50 is better)
    pct_balance = 100 - abs(percent_means[0] - percent_means[1])
    rank_balance = 100 - abs(rank_means[0] - rank_means[1])
    
    # Stability (lower disagreement std is better)
    pct_stability = 100 - metrics['disagreement_rate'].std() * 200
    rank_stability = 100 - metrics['disagreement_rate'].std() * 200  # Same for now
    
    pct_scores = [percent_means[0], percent_means[1], pct_balance, max(0, pct_stability)]
    rank_scores = [rank_means[0], rank_means[1], rank_balance, max(0, rank_stability)]
    
    x = np.arange(len(metrics_names))
    bars1 = ax4.barh(x - width/2, pct_scores, width, label='Percentage', 
                     color=COLORS['percent'], alpha=0.8)
    bars2 = ax4.barh(x + width/2, rank_scores, width, label='Rank', 
                     color=COLORS['rank'], alpha=0.8)
    
    ax4.set_xlabel('Score (%)', fontweight='bold')
    ax4.set_title('(d) Method Performance Metrics', fontweight='bold')
    ax4.set_yticks(x)
    ax4.set_yticklabels(metrics_names)
    ax4.legend(loc='lower right')
    ax4.set_xlim(0, 100)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig7_summary_statistics.png')
    plt.close()
    print("Figure 7 saved: fig7_summary_statistics.png")


# ============================================================================
# Figure 8: Era-Based Analysis
# ============================================================================
def fig8_era_analysis(data):
    """Analyze method performance by historical era"""
    metrics = data['season_metrics']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Define eras
    eras = {
        'Rank Era\n(S1-2)': (1, 2),
        'Percent Era\n(S3-27)': (3, 27),
        'Rank+Save Era\n(S28-34)': (28, 34)
    }
    
    era_stats = []
    for era_name, (start, end) in eras.items():
        era_data = metrics[(metrics['season'] >= start) & (metrics['season'] <= end)]
        era_stats.append({
            'era': era_name,
            'disagree': era_data['disagreement_rate'].mean() * 100,
            'fan_align_pct': era_data['percent_fan_align'].mean() * 100,
            'fan_align_rank': era_data['rank_fan_align'].mean() * 100,
            'judge_align_pct': era_data['percent_judge_align'].mean() * 100,
            'judge_align_rank': era_data['rank_judge_align'].mean() * 100
        })
    
    era_df = pd.DataFrame(era_stats)
    
    # Left: Disagreement by era
    ax1 = axes[0]
    colors_era = ['#3498DB', '#2ECC71', '#E74C3C']
    bars = ax1.bar(era_df['era'], era_df['disagree'], color=colors_era, 
                   alpha=0.8, edgecolor='white', linewidth=2)
    
    for bar, val in zip(bars, era_df['disagree']):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.1f}%', ha='center', fontweight='bold')
    
    ax1.set_ylabel('Average Disagreement Rate (%)', fontweight='bold')
    ax1.set_title('(a) Method Disagreement by Era', fontweight='bold')
    ax1.set_ylim(0, max(era_df['disagree']) * 1.3)
    
    # Right: Grouped bar for alignment
    ax2 = axes[1]
    x = np.arange(len(era_df))
    width = 0.2
    
    bars1 = ax2.bar(x - 1.5*width, era_df['fan_align_pct'], width, 
                    label='Fan (Pct)', color=COLORS['percent'], alpha=0.7)
    bars2 = ax2.bar(x - 0.5*width, era_df['fan_align_rank'], width,
                    label='Fan (Rank)', color=COLORS['rank'], alpha=0.7)
    bars3 = ax2.bar(x + 0.5*width, era_df['judge_align_pct'], width,
                    label='Judge (Pct)', color=COLORS['percent'], alpha=0.4, hatch='//')
    bars4 = ax2.bar(x + 1.5*width, era_df['judge_align_rank'], width,
                    label='Judge (Rank)', color=COLORS['rank'], alpha=0.4, hatch='//')
    
    ax2.set_ylabel('Alignment Rate (%)', fontweight='bold')
    ax2.set_title('(b) Alignment Rates by Era and Method', fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(era_df['era'])
    ax2.legend(loc='upper right', ncol=2)
    ax2.set_ylim(0, 100)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig8_era_analysis.png')
    plt.close()
    print("Figure 8 saved: fig8_era_analysis.png")


# ============================================================================
# Figure 9: Controversy Timeline Visualization
# ============================================================================
def fig9_controversy_timeline(data):
    """Create timeline visualization for controversy cases"""
    cases = data['cases']
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=False)
    
    case_order = ['Jerry Rice', 'Billy Ray Cyrus', 'Bristol Palin', 'Bobby Bones']
    case_seasons = [2, 4, 11, 27]
    
    for idx, (name, season) in enumerate(zip(case_order, case_seasons)):
        ax = axes[idx]
        
        if name in cases:
            case_df, _ = cases[name]
            weeks = case_df['week'].values
            
            # Dual y-axis for rank comparison
            ax2 = ax.twinx()
            
            if 'judge_rank' in case_df.columns:
                ax.plot(weeks, case_df['judge_rank'], 's-', color=COLORS['judge'],
                       linewidth=2.5, markersize=10, label='Judge Rank')
            if 'fan_rank' in case_df.columns:
                ax.plot(weeks, case_df['fan_rank'], 'o-', color=COLORS['fan'],
                       linewidth=2.5, markersize=10, label='Fan Rank')
            
            if 'percent_method_rank' in case_df.columns:
                ax2.fill_between(weeks, case_df['percent_method_rank'], alpha=0.2, 
                                color=COLORS['percent'])
                ax2.plot(weeks, case_df['percent_method_rank'], '--', 
                        color=COLORS['percent'], linewidth=1.5, label='Combined (Pct)')
            if 'rank_method_rank' in case_df.columns:
                ax2.fill_between(weeks, case_df['rank_method_rank'], alpha=0.2,
                                color=COLORS['rank'])
                ax2.plot(weeks, case_df['rank_method_rank'], ':', 
                        color=COLORS['rank'], linewidth=1.5, label='Combined (Rank)')
            
            ax.set_ylabel('Individual Rank', fontweight='bold')
            ax2.set_ylabel('Combined Rank', fontweight='bold')
            ax.invert_yaxis()
            ax2.invert_yaxis()
            
            ax.set_title(f'{name} (Season {season})', fontweight='bold', fontsize=12)
            
            if idx == 0:
                lines1, labels1 = ax.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right', ncol=2)
        
        if idx == len(case_order) - 1:
            ax.set_xlabel('Week', fontweight='bold')
    
    plt.suptitle('Controversy Cases: Rank Evolution Through Competition',
                fontweight='bold', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig9_controversy_timeline.png')
    plt.close()
    print("Figure 9 saved: fig9_controversy_timeline.png")
# ============================================================================
# Figure 14: Stacked Bar - Elimination Outcomes by Method
# ============================================================================
def fig14_stacked_outcomes(data):
    """Create stacked bar chart showing elimination outcome breakdown"""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    full_df = data['full_analysis']
    
    # Group by season
    if 'percent_matches_fan' not in full_df.columns:
        # Calculate from existing columns if needed
        print("Skipping fig14: Required columns not found")
        return
    
    season_outcomes = full_df.groupby('season').agg({
        'percent_matches_fan': 'sum',
        'percent_matches_judge': 'sum',
        'rank_matches_fan': 'sum',
        'rank_matches_judge': 'sum'
    }).reset_index()
    
    # Stacked bar for percentage method
    seasons = season_outcomes['season'].values
    
    # Calculate "neither" category
    total_weeks = full_df.groupby('season').size().values
    
    width = 0.4
    x = np.arange(len(seasons))
    
    # Plot stacked bars
    ax.bar(x - width/2, season_outcomes['percent_matches_fan'], width, 
           label='Matches Fan (Pct)', color=COLORS['fan'], alpha=0.8)
    ax.bar(x - width/2, season_outcomes['percent_matches_judge'], width,
           bottom=season_outcomes['percent_matches_fan'],
           label='Matches Judge (Pct)', color=COLORS['judge'], alpha=0.8)
    
    ax.bar(x + width/2, season_outcomes['rank_matches_fan'], width,
           label='Matches Fan (Rank)', color=COLORS['fan'], alpha=0.4, hatch='//')
    ax.bar(x + width/2, season_outcomes['rank_matches_judge'], width,
           bottom=season_outcomes['rank_matches_fan'],
           label='Matches Judge (Rank)', color=COLORS['judge'], alpha=0.4, hatch='//')
    
    ax.set_xlabel('Season', fontweight='bold')
    ax.set_ylabel('Number of Matches', fontweight='bold')
    ax.set_title('Elimination Outcome Alignment: Fan vs Judge Preferences by Method',
                 fontweight='bold', fontsize=14)
    ax.set_xticks(x[::3])
    ax.set_xticklabels(seasons[::3].astype(int))
    ax.legend(loc='upper right', ncol=2)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig14_stacked_outcomes.png')
    plt.close()
    print("Figure 14 saved: fig14_stacked_outcomes.png")


# ============================================================================
# Figure 15: Correlation Matrix - Method Metrics
# ============================================================================
def fig15_correlation_matrix(data):
    """Create correlation matrix of various method metrics"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    metrics = data['season_metrics']
    
    # Select numeric columns for correlation
    corr_cols = ['disagreement_rate', 'percent_fan_align', 'percent_judge_align',
                 'rank_fan_align', 'rank_judge_align']
    
    available_cols = [c for c in corr_cols if c in metrics.columns]
    
    if len(available_cols) < 2:
        print("Skipping fig15: Not enough columns for correlation")
        return
    
    corr_matrix = metrics[available_cols].corr()
    
    # Rename for display
    rename_map = {
        'disagreement_rate': 'Disagree Rate',
        'percent_fan_align': 'Fan Align (Pct)',
        'percent_judge_align': 'Judge Align (Pct)',
        'rank_fan_align': 'Fan Align (Rank)',
        'rank_judge_align': 'Judge Align (Rank)'
    }
    corr_matrix = corr_matrix.rename(index=rename_map, columns=rename_map)
    
    # Create heatmap
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                cmap='RdBu_r', center=0, ax=ax,
                square=True, linewidths=2, linecolor='white',
                cbar_kws={'shrink': 0.8, 'label': 'Correlation'})
    
    ax.set_title('Correlation Matrix: Voting Method Metrics', 
                 fontweight='bold', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig15_correlation_matrix.png')
    plt.close()
    print("Figure 15 saved: fig15_correlation_matrix.png")


# ============================================================================
# Figure 16: Butterfly Chart - Method Comparison
# ============================================================================
def fig16_butterfly_chart(data):
    """Create butterfly chart comparing two methods side by side"""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    metrics = data['season_metrics']
    seasons = metrics['season'].values[:20]  # First 20 seasons for clarity
    
    pct_fan = metrics['percent_fan_align'].values[:20] * 100
    rank_fan = metrics['rank_fan_align'].values[:20] * 100
    
    y = np.arange(len(seasons))
    
    # Left side (Percentage method) - negative for butterfly effect
    ax.barh(y, -pct_fan, height=0.7, color=COLORS['percent'], alpha=0.8,
            label='Percentage Method')
    
    # Right side (Rank method)
    ax.barh(y, rank_fan, height=0.7, color=COLORS['rank'], alpha=0.8,
            label='Rank Method')
    
    # Add center line
    ax.axvline(0, color='black', linewidth=1.5)
    
    # Labels
    ax.set_yticks(y)
    ax.set_yticklabels([f'S{int(s)}' for s in seasons])
    ax.set_xlabel('Fan Alignment Rate (%)', fontweight='bold')
    ax.set_ylabel('Season', fontweight='bold')
    ax.set_title('Butterfly Chart: Fan Alignment by Method',
                 fontweight='bold', fontsize=14)
    
    # Custom x-axis labels (absolute values)
    ticks = ax.get_xticks()
    ax.set_xticklabels([f'{abs(int(t))}%' for t in ticks])
    
    # Add method labels
    ax.text(-50, len(seasons), 'Percentage Method', ha='center', 
            fontweight='bold', color=COLORS['percent'], fontsize=12)
    ax.text(50, len(seasons), 'Rank Method', ha='center',
            fontweight='bold', color=COLORS['rank'], fontsize=12)
    
    ax.legend(loc='lower right')
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig16_butterfly_chart.png')
    plt.close()
    print("Figure 16 saved: fig16_butterfly_chart.png")


# ============================================================================
# Figure 19: MC Risk Consolidated - All Contestants in One Figure
# ============================================================================
def fig19_mc_risk_consolidated(data):
    """Create a single consolidated MC risk figure with all contestants"""
    mc_results = data['mc_results']
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    case_colors = {
        'Jerry Rice': '#E74C3C',        # Red
        'Billy Ray Cyrus': '#3498DB',   # Blue
        'Bristol Palin': '#2ECC71',     # Green
        'Bobby Bones': '#9B59B6'        # Purple
    }
    
    case_seasons = {
        'Jerry Rice': 2,
        'Billy Ray Cyrus': 4,
        'Bristol Palin': 11,
        'Bobby Bones': 27
    }
    
    line_styles = {
        'prob_elim_percent': '-',   # Solid for Percentage
        'prob_elim_rank': '--',     # Dashed for Rank
        'prob_elim_save': ':'       # Dotted for Save
    }
    
    markers = {
        'prob_elim_percent': 'o',
        'prob_elim_rank': 's', 
        'prob_elim_save': '^'
    }
    
    method_labels = {
        'prob_elim_percent': 'Percent Method',
        'prob_elim_rank': 'Rank Method',
        'prob_elim_save': 'Rank + Save'
    }
    
    # Plot all data
    plotted_methods = set()
    for name, mc_df in mc_results.items():
        if mc_df is None or len(mc_df) == 0:
            continue
        
        color = case_colors.get(name, 'gray')
        season = case_seasons.get(name, 0)
        weeks = mc_df['week'].values
        
        for col_name in ['prob_elim_percent', 'prob_elim_rank', 'prob_elim_save']:
            if col_name not in mc_df.columns:
                continue
            
            values = mc_df[col_name].values
            style = line_styles[col_name]
            marker = markers[col_name]
            
            # Label for legend
            label = f'{name} (S{season})' if col_name == 'prob_elim_percent' else None
            
            ax.plot(weeks, values, f'{marker}{style}', color=color,
                   linewidth=2, markersize=6, alpha=0.85, label=label)
            
            plotted_methods.add(col_name)
    
    # Add high risk zone
    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.5, linewidth=1.5)
    ax.fill_between([0, 12], 0.5, 1, alpha=0.08, color='red')
    ax.text(11.8, 0.75, 'High\nRisk', fontsize=10, color='red', alpha=0.7, ha='right')
    
    # Create method legend separately
    from matplotlib.lines import Line2D
    method_handles = [
        Line2D([0], [0], color='gray', linestyle='-', marker='o', label='Percent Method'),
        Line2D([0], [0], color='gray', linestyle='--', marker='s', label='Rank Method'),
        Line2D([0], [0], color='gray', linestyle=':', marker='^', label='Rank + Save')
    ]
    
    # Create contestant legend
    contestant_handles = [
        Line2D([0], [0], color=case_colors['Jerry Rice'], linewidth=3, label='Jerry Rice (S2)'),
        Line2D([0], [0], color=case_colors['Billy Ray Cyrus'], linewidth=3, label='Billy Ray Cyrus (S4)'),
        Line2D([0], [0], color=case_colors['Bristol Palin'], linewidth=3, label='Bristol Palin (S11)'),
        Line2D([0], [0], color=case_colors['Bobby Bones'], linewidth=3, label='Bobby Bones (S27)')
    ]
    
    # Add two legends
    legend1 = ax.legend(handles=contestant_handles, loc='upper left', title='Contestants',
                        framealpha=0.9, fontsize=10, title_fontsize=11)
    ax.add_artist(legend1)
    legend2 = ax.legend(handles=method_handles, loc='upper right', title='Methods',
                        framealpha=0.9, fontsize=10, title_fontsize=11)
    
    # Styling
    ax.set_xlabel('Week', fontweight='bold', fontsize=12)
    ax.set_ylabel('Probability of Elimination', fontweight='bold', fontsize=12)
    ax.set_title('Elimination Risk (Monte Carlo): All Controversy Cases\n(1000 simulations, 5% Noise in Fan Votes)', 
                 fontweight='bold', fontsize=14)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0.5, 11.5)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'fig19_mc_risk_consolidated.png', bbox_inches='tight')
    plt.close()
    print("Figure 19 saved: fig19_mc_risk_consolidated.png")

# ============================================================================
# Main Execution
# ============================================================================
def main():
    """Generate all visualizations"""
    print("="*60)
    print("Task 2 Visualization Generator")
    print("="*60)
    
    print("\nLoading data...")
    data = load_all_data()
    
    print("\nGenerating figures...")
    
    # Generate all figures (1-10)
    fig1_disagreement_heatmap(data)
    fig2_alignment_comparison(data)
    fig3_method_favoritism(data)
    fig4_controversy_radar(data)
    fig5_mc_elimination_risk(data)
    fig6_judges_save_impact(data)
    fig7_summary_statistics(data)
    fig8_era_analysis(data)
    fig9_controversy_timeline(data)
    fig10_recommendation_summary(data)
    
    # Generate additional figures (11-18)
    fig11_season_week_heatmap(data)
    fig12_violin_distribution(data)
    fig13_waterfall_impact(data)
    fig14_stacked_outcomes(data)
    fig15_correlation_matrix(data)
    fig16_butterfly_chart(data)
    fig17_lollipop_controversy(data)
    fig18_donut_performance(data)
    
    # Figure 19: Consolidated MC Risk
    fig19_mc_risk_consolidated(data)
    
    print("\n" + "="*60)
    print(f"All 19 figures saved to: {FIG_DIR}")
    print("="*60)


if __name__ == '__main__':
    main()
