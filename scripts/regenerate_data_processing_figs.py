"""
Regenerate polished figures for 2026_MCM_C/figs/data_processing/
with improved academic styling and fixed encoding issues.

Usage:
    python regenerate_data_processing_figs.py
"""

from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

# ============ Configuration ============
PROJECT_DIR = Path("2026_MCM_C")
RAW_CSV = PROJECT_DIR / "data" / "raw" / "2026_MCM_Problem_C_Data.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUT_DIR = PROJECT_DIR / "figs" / "data_processing"
FORMATS = ["png", "pdf"]

# ============ Academic Style Setup ============
def set_academic_style():
    """Set publication-quality matplotlib/seaborn style."""
    plt.rcParams.update({
        # Figure
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
        
        # Font - use standard academic fonts
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        
        # Axes
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#333333",
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.labelpad": 8,
        
        # Grid
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "grid.color": "#cccccc",
        
        # Ticks
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        
        # Legend
        "legend.frameon": False,
        "legend.loc": "best",
        
        # Lines
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
    })
    
    # Use a refined color palette
    sns.set_palette("deep")


# Elegant color palettes
PALETTE_SEQUENTIAL = sns.color_palette("Blues_d", n_colors=8)
PALETTE_DIVERGING = sns.color_palette("RdBu_r", n_colors=11)
PALETTE_CATEGORICAL = [
    "#2E86AB",  # Steel Blue
    "#A23B72",  # Raspberry
    "#F18F01",  # Orange
    "#C73E1D",  # Vermilion
    "#3B1F2B",  # Dark Purple
    "#44AF69",  # Green
    "#FCAB10",  # Gold
    "#5B5EA6",  # Slate Blue
]


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_fig(fig: plt.Figure, name: str) -> None:
    for fmt in FORMATS:
        fig.savefig(OUT_DIR / f"{name}.{fmt}")
    plt.close(fig)


def _read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, na_values=["NA", "N/A", ""])


# ============ Plot Functions ============

def plot_age_relationships():
    """Age vs avg judge score & Age vs final placement (side by side)."""
    features = _read_csv(PROCESSED_DIR / "contestants_features.csv")
    df = features.dropna(subset=["celebrity_age_during_season", "avg_score"]).copy()
    if df.empty:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: Age vs avg score
    sns.regplot(
        data=df,
        x="celebrity_age_during_season",
        y="avg_score",
        scatter_kws={"alpha": 0.4, "s": 25, "color": PALETTE_CATEGORICAL[0], "edgecolor": "white", "linewidth": 0.3},
        line_kws={"linewidth": 2.5, "color": PALETTE_CATEGORICAL[1]},
        ax=axes[0],
    )
    axes[0].set_title("Age vs avg judge score")
    axes[0].set_xlabel("Age during season")
    axes[0].set_ylabel("Avg judge score")
    
    # Right: Age vs placement
    placement_df = features.dropna(subset=["celebrity_age_during_season", "placement"]).copy()
    sns.regplot(
        data=placement_df,
        x="celebrity_age_during_season",
        y="placement",
        scatter_kws={"alpha": 0.4, "s": 25, "color": PALETTE_CATEGORICAL[0], "edgecolor": "white", "linewidth": 0.3},
        line_kws={"linewidth": 2.5, "color": PALETTE_CATEGORICAL[1]},
        ax=axes[1],
    )
    axes[1].invert_yaxis()
    axes[1].set_title("Age vs final placement")
    axes[1].set_xlabel("Age during season")
    axes[1].set_ylabel("Placement (1 = winner)")
    
    fig.tight_layout()
    save_fig(fig, "age_relationships")
    print("  ✓ age_relationships")


def plot_avg_score_heatmap_season_week():
    """Heatmap of avg judge score by season × week."""
    features = _read_csv(PROCESSED_DIR / "contestants_features.csv")
    df = features.dropna(subset=["avg_score"]).copy()
    piv = df.pivot_table(index="season", columns="week", values="avg_score", aggfunc="mean")
    
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(
        piv.sort_index(),
        cmap="magma",
        cbar_kws={"label": "Avg judge score", "shrink": 0.7},
        linewidths=0.5,
        linecolor="white",
        ax=ax,
    )
    ax.set_title("Avg judge score heatmap (season × week)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Season")
    
    fig.tight_layout()
    save_fig(fig, "avg_score_heatmap_season_week")
    print("  ✓ avg_score_heatmap_season_week")


def plot_avg_score_week_profile_by_voting_method():
    """Line plot of avg score over weeks, split by voting method."""
    features = _read_csv(PROCESSED_DIR / "contestants_features.csv")
    df = features.dropna(subset=["avg_score", "voting_method"]).copy()
    df["week"] = pd.to_numeric(df["week"], errors="coerce")
    
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.lineplot(
        data=df,
        x="week",
        y="avg_score",
        hue="voting_method",
        estimator="mean",
        errorbar=("ci", 95),
        linewidth=2.5,
        palette=[PALETTE_CATEGORICAL[0], PALETTE_CATEGORICAL[2]],
        ax=ax,
    )
    ax.set_title("Avg judge score over weeks by voting-method era")
    ax.set_xlabel("Week")
    ax.set_ylabel("Avg judge score")
    ax.legend(title="Voting method", frameon=True, fancybox=True, shadow=False, edgecolor="gray")
    
    fig.tight_layout()
    save_fig(fig, "avg_score_week_profile_by_voting_method")
    print("  ✓ avg_score_week_profile_by_voting_method")


def plot_celebrity_by_industry(top_n: int = 20):
    """Horizontal bar chart of celebrity count by industry."""
    raw = _read_csv(RAW_CSV)
    df = raw.dropna(subset=["celebrity_industry"]).copy()
    df["celebrity_industry"] = df["celebrity_industry"].astype(str).str.strip()
    counts = df["celebrity_industry"].value_counts()
    if counts.empty:
        return
    
    plot_df = counts.head(top_n).reset_index()
    plot_df.columns = ["industry", "count"]
    plot_df = plot_df.sort_values("count", ascending=True)
    
    # Create gradient colors
    colors = sns.color_palette("viridis", n_colors=len(plot_df))[::-1]
    
    fig, ax = plt.subplots(figsize=(11, 8))
    bars = ax.barh(plot_df["industry"], plot_df["count"], color=colors, edgecolor="white", linewidth=0.8, height=0.75)
    
    ax.set_xlabel("Number of Celebrities")
    ax.set_ylabel("Industry")
    ax.set_title(f"Celebrity Distribution by Industry (DWTS Seasons 1-34)")
    
    # Add value labels
    for bar, count in zip(bars, plot_df["count"]):
        ax.text(count + 0.8, bar.get_y() + bar.get_height()/2, f"{int(count)}",
                va="center", ha="left", fontsize=9, color="#555555", fontweight="medium")
    
    ax.set_xlim(0, plot_df["count"].max() * 1.12)
    fig.tight_layout()
    save_fig(fig, "celebrity_by_industry")
    print("  ✓ celebrity_by_industry")


def plot_corr_heatmap_numeric():
    """Correlation heatmap of numeric features."""
    merged = _read_csv(PROCESSED_DIR / "merged_data.csv")
    numeric = merged.select_dtypes(include=[np.number]).copy()
    if numeric.shape[1] < 2:
        return
    
    corr = numeric.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1,
        vmax=1,
        linewidths=0.3,
        linecolor="white",
        cbar_kws={"shrink": 0.75, "label": "Pearson r"},
        square=True,
        ax=ax,
    )
    ax.set_title("Correlation heatmap (numeric features)")
    
    # Rotate labels for readability
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)
    
    fig.tight_layout()
    save_fig(fig, "corr_heatmap_numeric")
    print("  ✓ corr_heatmap_numeric")


def plot_viewers_by_season_week():
    """Time series of viewership across all season-weeks."""
    ratings = _read_csv(PROCESSED_DIR / "ratings_clean.csv")
    df = ratings.dropna(subset=["viewers_millions", "season", "week"]).copy()
    df["season"] = pd.to_numeric(df["season"], errors="coerce")
    df["week"] = pd.to_numeric(df["week"], errors="coerce")
    df = df.sort_values(["season", "week"])
    df["season_week"] = df["season"].astype(str) + "-" + df["week"].astype(int).astype(str)
    df = df.reset_index(drop=True)
    
    # Create x-axis labels at intervals
    df["x"] = range(len(df))
    
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["x"], df["viewers_millions"], color=PALETTE_CATEGORICAL[0], linewidth=1.5, alpha=0.9)
    ax.scatter(df["x"], df["viewers_millions"], color=PALETTE_CATEGORICAL[0], s=15, alpha=0.7, edgecolor="white", linewidth=0.3)
    
    # Set sparse x-ticks
    tick_indices = np.linspace(0, len(df)-1, 15, dtype=int)
    ax.set_xticks(tick_indices)
    ax.set_xticklabels([f"S{int(df.iloc[i]['season'])}W{int(df.iloc[i]['week'])}" for i in tick_indices], rotation=45, ha="right")
    
    ax.set_title("DWTS Viewership by Season-Week")
    ax.set_xlabel("All Season-Weeks (chronological)")
    ax.set_ylabel("Viewers (millions)")
    ax.legend(["Season-week viewership"], loc="upper right", frameon=True)
    
    fig.tight_layout()
    save_fig(fig, "viewers_by_season_week")
    print("  ✓ viewers_by_season_week")


def plot_viewers_vs_scores_reg():
    """Regression plots: Viewership vs avg/total judge score."""
    merged = _read_csv(PROCESSED_DIR / "merged_data.csv")
    df = merged.dropna(subset=["viewers_millions", "avg_score", "total_score"]).copy()
    if df.empty:
        return
    
    g = df.groupby(["season", "week"], as_index=False).agg(
        viewers_millions=("viewers_millions", "mean"),
        avg_score=("avg_score", "mean"),
        total_score=("total_score", "mean"),
    )
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    sns.regplot(
        data=g,
        x="viewers_millions",
        y="avg_score",
        scatter_kws={"alpha": 0.5, "s": 40, "color": PALETTE_CATEGORICAL[0], "edgecolor": "white", "linewidth": 0.5},
        line_kws={"linewidth": 2.5, "color": PALETTE_CATEGORICAL[1]},
        ax=axes[0],
    )
    axes[0].set_title("Viewership vs avg judge score (season-week mean)")
    axes[0].set_xlabel("Viewers (millions)")
    axes[0].set_ylabel("Avg judge score")
    
    sns.regplot(
        data=g,
        x="viewers_millions",
        y="total_score",
        scatter_kws={"alpha": 0.5, "s": 40, "color": PALETTE_CATEGORICAL[0], "edgecolor": "white", "linewidth": 0.5},
        line_kws={"linewidth": 2.5, "color": PALETTE_CATEGORICAL[1]},
        ax=axes[1],
    )
    axes[1].set_title("Viewership vs total judge score (season-week mean)")
    axes[1].set_xlabel("Viewers (millions)")
    axes[1].set_ylabel("Total judge score")
    
    fig.tight_layout()
    save_fig(fig, "viewers_vs_scores_reg")
    print("  ✓ viewers_vs_scores_reg")


def main():
    print("=" * 50)
    print("Regenerating polished figures for data_processing/")
    print("=" * 50)
    
    set_academic_style()
    ensure_dir(OUT_DIR)
    
    print("\nGenerating figures...")
    
    plot_age_relationships()
    plot_avg_score_heatmap_season_week()
    plot_avg_score_week_profile_by_voting_method()
    plot_celebrity_by_industry()
    plot_corr_heatmap_numeric()
    plot_viewers_by_season_week()
    plot_viewers_vs_scores_reg()
    
    print("\n" + "=" * 50)
    print(f"All figures saved to: {OUT_DIR}")
    print("=" * 50)


if __name__ == "__main__":
    main()
