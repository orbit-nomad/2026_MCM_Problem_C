"""
DWTS data visualizations (research-style) based on outputs from:
  - 2026_MCM_C/src/date_preprocess.py

This script reads processed CSVs under:
  2026_MCM_C/data/processed/
and saves figures to:
  2026_MCM_C/figs/visualizations/

Usage (from repo root / this workspace root):
  python date_preprocess_visualization.py --project-dir 2026_MCM_C
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


@dataclass(frozen=True)
class DataPaths:
    processed_dir: Path
    figs_dir: Path


def set_research_style() -> None:
    sns.set_theme(
        context="paper",
        style="ticks",
        palette="colorblind",
        font="DejaVu Sans",
        rc={
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.titlepad": 10,
            "axes.labelpad": 6,
            "legend.frameon": False,
        },
    )


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_figure(fig: plt.Figure, out_dir: Path, name: str, formats: Iterable[str]) -> None:
    for fmt in formats:
        fig.savefig(out_dir / f"{name}.{fmt}", bbox_inches="tight")


def _read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, na_values=["NA", "N/A", ""])


def load_raw_contestants(raw_csv: Path) -> pd.DataFrame:
    """Load raw DWTS contestant data (one row per celebrity per season)."""
    return _read_csv(raw_csv)


def load_processed(paths: DataPaths) -> dict[str, pd.DataFrame]:
    d = {}
    processed = paths.processed_dir

    d["merged"] = _read_csv(processed / "merged_data.csv")
    d["features"] = _read_csv(processed / "contestants_features.csv")
    d["long"] = _read_csv(processed / "contestants_long.csv")
    d["ratings"] = _read_csv(processed / "ratings_clean.csv")
    d["trends_cont"] = _read_csv(processed / "trends_contestants_clean.csv")
    d["trends_show"] = _read_csv(processed / "trends_show_clean.csv")
    d["bottom_two"] = _read_csv(processed / "bottom_two_parsed.csv")
    d["info"] = _read_csv(processed / "contestants_info.csv")

    for key in ["merged", "features", "ratings", "trends_cont", "trends_show"]:
        if "air_date" in d[key].columns:
            d[key]["air_date"] = pd.to_datetime(d[key]["air_date"], errors="coerce")

    return d


def _top_categories(s: pd.Series, n: int = 12) -> list[str]:
    s = s.dropna().astype(str)
    return s.value_counts().head(n).index.tolist()


def plot_numeric_correlation(df: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    numeric = df.select_dtypes(include=[np.number]).copy()
    if numeric.shape[1] < 2:
        return
    corr = numeric.corr(numeric_only=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="vlag",
        center=0.0,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        ax=ax,
    )
    ax.set_title("Correlation heatmap (numeric features)")
    fig.tight_layout()
    save_figure(fig, out_dir, "corr_heatmap_numeric", formats)
    plt.close(fig)


def plot_missingness_trends_heatmap(merged: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    tmp = merged.copy()
    tmp["has_trends"] = tmp["trend_name"].notna().astype(int)
    piv = tmp.pivot_table(index="season", columns="week", values="has_trends", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        piv.sort_index(),
        cmap="mako",
        vmin=0,
        vmax=1,
        cbar_kws={"label": "Trends coverage rate"},
        ax=ax,
    )
    ax.set_title("Google Trends coverage (season x week)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Season")
    fig.tight_layout()
    save_figure(fig, out_dir, "trends_coverage_heatmap", formats)
    plt.close(fig)


def plot_ratings_by_season(ratings: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = ratings.dropna(subset=["viewers_millions"]).copy()
    season_mean = df.groupby("season", as_index=False)["viewers_millions"].mean()

    fig, ax = plt.subplots(figsize=(11, 4))
    sns.lineplot(data=season_mean, x="season", y="viewers_millions", marker="o", linewidth=1.8, ax=ax)
    ax.set_title("Average viewership by season")
    ax.set_xlabel("Season")
    ax.set_ylabel("Viewers (millions)")
    fig.tight_layout()
    save_figure(fig, out_dir, "ratings_mean_by_season", formats)
    plt.close(fig)


def plot_ratings_within_season(ratings: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = ratings.dropna(subset=["viewers_millions"]).copy()
    df["week"] = pd.to_numeric(df["week"], errors="coerce")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.lineplot(
        data=df,
        x="week",
        y="viewers_millions",
        estimator="mean",
        errorbar=("ci", 95),
        linewidth=2.0,
        ax=ax,
    )
    ax.set_title("Average viewership across weeks (mean ± 95% CI)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Viewers (millions)")
    fig.tight_layout()
    save_figure(fig, out_dir, "ratings_week_profile", formats)
    plt.close(fig)


def plot_contestant_count_by_season(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.copy()
    df["week"] = pd.to_numeric(df["week"], errors="coerce")
    week1 = df[df["week"] == 1].copy()
    counts = week1.groupby("season", as_index=False)["celebrity_name"].nunique().rename(columns={"celebrity_name": "n_contestants"})

    fig, ax = plt.subplots(figsize=(11, 4))
    sns.barplot(data=counts, x="season", y="n_contestants", color=sns.color_palette("colorblind")[0], ax=ax)
    ax.set_title("Number of contestants (week 1) by season")
    ax.set_xlabel("Season")
    ax.set_ylabel("Contestants")
    ax.tick_params(axis="x", labelrotation=90)
    fig.tight_layout()
    save_figure(fig, out_dir, "contestants_count_by_season", formats)
    plt.close(fig)


def plot_score_distributions(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.dropna(subset=["avg_score", "total_score"]).copy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df["avg_score"], kde=True, bins=40, ax=axes[0])
    axes[0].set_title("Distribution of avg judge score")
    axes[0].set_xlabel("Average judge score")

    sns.histplot(df["total_score"], kde=True, bins=40, ax=axes[1])
    axes[1].set_title("Distribution of total judge score")
    axes[1].set_xlabel("Total judge score")

    fig.tight_layout()
    save_figure(fig, out_dir, "score_distributions", formats)
    plt.close(fig)


def plot_avg_score_by_week(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.dropna(subset=["avg_score"]).copy()
    df["week"] = pd.to_numeric(df["week"], errors="coerce")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.boxplot(data=df, x="week", y="avg_score", color=sns.color_palette("colorblind")[2], fliersize=1.5, ax=ax)
    ax.set_title("Avg judge score by week (all seasons)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Average judge score")
    fig.tight_layout()
    save_figure(fig, out_dir, "avg_score_box_by_week", formats)
    plt.close(fig)


def plot_avg_score_by_season(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.dropna(subset=["avg_score"]).copy()
    season_mean = df.groupby("season", as_index=False)["avg_score"].mean()

    fig, ax = plt.subplots(figsize=(11, 4))
    sns.lineplot(data=season_mean, x="season", y="avg_score", marker="o", linewidth=1.8, ax=ax)
    ax.set_title("Average judge score by season")
    ax.set_xlabel("Season")
    ax.set_ylabel("Avg judge score")
    fig.tight_layout()
    save_figure(fig, out_dir, "avg_score_mean_by_season", formats)
    plt.close(fig)


def plot_outlier_rate(long_df: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = long_df.copy()
    if "score_is_outlier" not in df.columns:
        return
    df = df[df["score"].notna()].copy()
    season_rate = df.groupby("season", as_index=False)["score_is_outlier"].mean()

    fig, ax = plt.subplots(figsize=(11, 4))
    sns.lineplot(data=season_rate, x="season", y="score_is_outlier", marker="o", linewidth=1.8, ax=ax)
    ax.set_title("Outlier rate in judge scores (>11 or <0) by season")
    ax.set_xlabel("Season")
    ax.set_ylabel("Outlier rate")
    fig.tight_layout()
    save_figure(fig, out_dir, "outlier_rate_by_season", formats)
    plt.close(fig)


def plot_elimination_counts(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.copy()
    df["week"] = pd.to_numeric(df["week"], errors="coerce")
    elim = df.groupby(["season", "week"], as_index=False)["eliminated_this_week"].sum()

    fig, ax = plt.subplots(figsize=(11, 4))
    sns.histplot(elim["eliminated_this_week"], discrete=True, ax=ax)
    ax.set_title("Distribution of eliminations per week (all seasons)")
    ax.set_xlabel("Number eliminated in a week")
    ax.set_ylabel("Count of season-weeks")
    fig.tight_layout()
    save_figure(fig, out_dir, "eliminations_per_week_hist", formats)
    plt.close(fig)


def plot_remaining_over_weeks(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.copy()
    df["week"] = pd.to_numeric(df["week"], errors="coerce")
    rem = df.groupby(["season", "week"], as_index=False)["n_remaining"].first()

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.lineplot(data=rem, x="week", y="n_remaining", estimator="mean", errorbar=("ci", 95), linewidth=2.0, ax=ax)
    ax.set_title("Contestants remaining over weeks (mean ± 95% CI)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Number of contestants remaining")
    fig.tight_layout()
    save_figure(fig, out_dir, "n_remaining_week_profile", formats)
    plt.close(fig)


def plot_bottom_two_vs_rank(merged: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = merged.copy()
    df = df[df["bottom_two_known"] == 1].copy()
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.violinplot(
        data=df,
        x="in_bottom_two",
        y="weekly_rank",
        inner="quartile",
        cut=0,
        color=sns.color_palette("colorblind")[0],
        ax=ax,
    )
    ax.set_title("Weekly rank vs Bottom-Two status (only weeks with known Bottom-Two)")
    ax.set_xlabel("In bottom two (0/1)")
    ax.set_ylabel("Weekly judges rank (1 = best)")
    fig.tight_layout()
    save_figure(fig, out_dir, "bottom_two_vs_weekly_rank_violin", formats)
    plt.close(fig)


def plot_trends_vs_scores(merged: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = merged.dropna(subset=["trend_name", "judges_percent"]).copy()
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.regplot(
        data=df,
        x="trend_name",
        y="judges_percent",
        scatter_kws={"alpha": 0.25, "s": 18},
        line_kws={"linewidth": 2},
        ax=ax,
    )
    ax.set_title("Contestant trend vs judges percent (season-week level)")
    ax.set_xlabel("Google Trends (contestant)")
    ax.set_ylabel("Judges percent")
    fig.tight_layout()
    save_figure(fig, out_dir, "trend_name_vs_judges_percent_reg", formats)
    plt.close(fig)


def plot_trend_ratio_vs_bottom_two(merged: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = merged.copy()
    df = df[(df["bottom_two_known"] == 1) & df["ratio_name_to_show"].notna()].copy()
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(
        data=df,
        x="in_bottom_two",
        y="ratio_name_to_show",
        palette="colorblind",
        ax=ax,
    )
    ax.set_yscale("log")
    ax.set_title("Trend ratio (name/show) vs Bottom-Two (log scale)")
    ax.set_xlabel("In bottom two (0/1)")
    ax.set_ylabel("ratio_name_to_show (log)")
    fig.tight_layout()
    save_figure(fig, out_dir, "trend_ratio_vs_bottom_two_box", formats)
    plt.close(fig)


def plot_age_relationships(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.dropna(subset=["celebrity_age_during_season", "avg_score"]).copy()
    if df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.regplot(
        data=df,
        x="celebrity_age_during_season",
        y="avg_score",
        scatter_kws={"alpha": 0.25, "s": 18},
        line_kws={"linewidth": 2},
        ax=axes[0],
    )
    axes[0].set_title("Age vs avg judge score")
    axes[0].set_xlabel("Age during season")
    axes[0].set_ylabel("Avg judge score")

    placement_df = features.dropna(subset=["celebrity_age_during_season", "placement"]).copy()
    sns.regplot(
        data=placement_df,
        x="celebrity_age_during_season",
        y="placement",
        scatter_kws={"alpha": 0.25, "s": 18},
        line_kws={"linewidth": 2},
        ax=axes[1],
    )
    axes[1].invert_yaxis()
    axes[1].set_title("Age vs final placement")
    axes[1].set_xlabel("Age during season")
    axes[1].set_ylabel("Placement (1 = winner)")

    fig.tight_layout()
    save_figure(fig, out_dir, "age_relationships", formats)
    plt.close(fig)


def plot_industry_effects(features: pd.DataFrame, out_dir: Path, formats: list[str], top_n: int = 12) -> None:
    df = features.dropna(subset=["celebrity_industry", "avg_score"]).copy()
    if df.empty:
        return

    top = _top_categories(df["celebrity_industry"], n=top_n)
    df = df[df["celebrity_industry"].isin(top)].copy()
    order = df.groupby("celebrity_industry")["avg_score"].mean().sort_values(ascending=False).index.tolist()

    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.boxplot(
        data=df,
        y="celebrity_industry",
        x="avg_score",
        order=order,
        color=sns.color_palette("colorblind")[3],
        fliersize=1.5,
        ax=ax,
    )
    ax.set_title(f"Avg judge score by industry (top {top_n} by frequency)")
    ax.set_xlabel("Avg judge score")
    ax.set_ylabel("Industry")
    fig.tight_layout()
    save_figure(fig, out_dir, "industry_vs_avg_score_box", formats)
    plt.close(fig)


# ---- Raw data: celebrity vs 职业 (industry) and celebrity vs 年龄分段 (age segments) ----

_CJK_RC = {"font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False}


def plot_celebrity_by_industry(raw: pd.DataFrame, out_dir: Path, formats: list[str], top_n: int = 20) -> None:
    """名人数量按职业分布（基于原始数据）。"""
    df = raw.dropna(subset=["celebrity_industry"]).copy()
    df["celebrity_industry"] = df["celebrity_industry"].astype(str).str.strip()
    counts = df["celebrity_industry"].value_counts()
    if counts.empty:
        return
    plot_df = counts.head(top_n).reset_index()
    plot_df.columns = ["industry", "count"]
    plot_df = plot_df.sort_values("count", ascending=True)

    with plt.rc_context(_CJK_RC):
        fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.32)))
        palette = sns.color_palette("viridis", n_colors=len(plot_df))[::-1]
        ax.barh(plot_df["industry"], plot_df["count"], color=palette, edgecolor="white", linewidth=0.6)
        ax.set_xlabel("参赛名人数量", fontsize=11)
        ax.set_ylabel("职业 (Industry)", fontsize=11)
        ax.set_title("Celebrity 与职业分布 (DWTS 1–34 季)", fontsize=13, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for i, (_, row) in enumerate(plot_df.iterrows()):
            ax.text(row["count"] + 0.3, i, str(int(row["count"])), va="center", fontsize=9, color="gray")
        fig.tight_layout()
        save_figure(fig, out_dir, "celebrity_by_industry", formats)
        plt.close(fig)


def plot_celebrity_by_age_segment(raw: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    """名人数量按年龄分段分布（基于原始数据）。"""
    df = raw.dropna(subset=["celebrity_age_during_season"]).copy()
    age = pd.to_numeric(df["celebrity_age_during_season"], errors="coerce")
    df = df.loc[age.notna()].copy()
    df["age"] = age.loc[age.notna()].astype(int)
    if df.empty:
        return

    bins = [14, 25, 35, 45, 55, 65, 100]
    labels = ["14–24", "25–34", "35–44", "45–54", "55–64", "65+"]
    df["age_segment"] = pd.cut(df["age"], bins=bins, labels=labels, right=False)
    df = df[df["age_segment"].notna()].copy()
    counts = df["age_segment"].value_counts().sort_index()
    plot_df = counts.reindex(labels).fillna(0).astype(int).reset_index()
    plot_df.columns = ["age_segment", "count"]

    with plt.rc_context(_CJK_RC):
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = sns.color_palette("rocket", n_colors=len(plot_df))
        bars = ax.bar(plot_df["age_segment"], plot_df["count"], color=colors, edgecolor="white", linewidth=0.8)
        ax.set_xlabel("年龄分段 (岁)", fontsize=11)
        ax.set_ylabel("参赛名人数量", fontsize=11)
        ax.set_title("Celebrity 与年龄分段分布 (DWTS 1–34 季)", fontsize=13, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, count in zip(bars, plot_df["count"]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5, str(int(count)),
                    ha="center", va="bottom", fontsize=10, fontweight="medium")
        fig.tight_layout()
        save_figure(fig, out_dir, "celebrity_by_age_segment", formats)
        plt.close(fig)


def plot_pro_dancer_effects(features: pd.DataFrame, out_dir: Path, formats: list[str], top_n: int = 15) -> None:
    df = features.dropna(subset=["ballroom_partner", "avg_score"]).copy()
    if df.empty:
        return

    top = _top_categories(df["ballroom_partner"], n=top_n)
    df = df[df["ballroom_partner"].isin(top)].copy()
    order = df.groupby("ballroom_partner")["avg_score"].mean().sort_values(ascending=False).index.tolist()

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.pointplot(
        data=df,
        y="ballroom_partner",
        x="avg_score",
        order=order,
        errorbar=("ci", 95),
        linestyle="none",
        color=sns.color_palette("colorblind")[1],
        ax=ax,
    )
    ax.set_title(f"Avg judge score by pro dancer (top {top_n} by frequency; mean ± 95% CI)")
    ax.set_xlabel("Avg judge score")
    ax.set_ylabel("Pro dancer")
    fig.tight_layout()
    save_figure(fig, out_dir, "pro_dancer_avg_score_point", formats)
    plt.close(fig)


def plot_weekly_profiles_by_voting_method(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.dropna(subset=["avg_score", "voting_method"]).copy()
    df["week"] = pd.to_numeric(df["week"], errors="coerce")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.lineplot(
        data=df,
        x="week",
        y="avg_score",
        hue="voting_method",
        estimator="mean",
        errorbar=("ci", 95),
        linewidth=2.0,
        ax=ax,
    )
    ax.set_title("Avg judge score over weeks by voting-method era")
    ax.set_xlabel("Week")
    ax.set_ylabel("Avg judge score")
    ax.legend(title="Voting method")
    fig.tight_layout()
    save_figure(fig, out_dir, "avg_score_week_profile_by_voting_method", formats)
    plt.close(fig)


def plot_trends_show_vs_ratings(merged: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = merged.dropna(subset=["trend_show", "viewers_millions"]).copy()
    if df.empty:
        return

    # Aggregate to season-week to avoid double-counting contestants
    g = df.groupby(["season", "week"], as_index=False).agg(
        viewers_millions=("viewers_millions", "mean"),
        trend_show=("trend_show", "mean"),
    )

    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.regplot(
        data=g,
        x="trend_show",
        y="viewers_millions",
        scatter_kws={"alpha": 0.35, "s": 24},
        line_kws={"linewidth": 2},
        ax=ax,
    )
    ax.set_title("Show-level trend vs viewership (season-week)")
    ax.set_xlabel("Google Trends (show)")
    ax.set_ylabel("Viewers (millions)")
    fig.tight_layout()
    save_figure(fig, out_dir, "trend_show_vs_viewers_reg", formats)
    plt.close(fig)


def plot_num_judges_by_week(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.dropna(subset=["num_judges"]).copy()
    df["week"] = pd.to_numeric(df["week"], errors="coerce")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.lineplot(
        data=df,
        x="week",
        y="num_judges",
        estimator="mean",
        errorbar=("ci", 95),
        linewidth=2.0,
        ax=ax,
    )
    ax.set_title("Number of judges recorded by week (mean ± 95% CI)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Judges count")
    fig.tight_layout()
    save_figure(fig, out_dir, "num_judges_week_profile", formats)
    plt.close(fig)


def plot_num_judges_distribution(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.dropna(subset=["num_judges"]).copy()

    fig, ax = plt.subplots(figsize=(6.5, 4))
    sns.histplot(df["num_judges"], discrete=True, ax=ax)
    ax.set_title("Distribution of judges count per contestant-week")
    ax.set_xlabel("Judges count")
    ax.set_ylabel("Count")
    fig.tight_layout()
    save_figure(fig, out_dir, "num_judges_hist", formats)
    plt.close(fig)


def plot_judges_percent_distribution(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.dropna(subset=["judges_percent"]).copy()

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["judges_percent"], bins=40, kde=True, ax=ax)
    ax.set_title("Distribution of judges percent (within week)")
    ax.set_xlabel("Judges percent")
    ax.set_ylabel("Count")
    fig.tight_layout()
    save_figure(fig, out_dir, "judges_percent_distribution", formats)
    plt.close(fig)


def plot_scores_vs_viewers(merged: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    # Aggregate to season-week to avoid double-counting contestants
    df = merged.dropna(subset=["viewers_millions", "avg_score", "total_score"]).copy()
    if df.empty:
        return

    g = df.groupby(["season", "week"], as_index=False).agg(
        viewers_millions=("viewers_millions", "mean"),
        avg_score=("avg_score", "mean"),
        total_score=("total_score", "mean"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.regplot(
        data=g,
        x="viewers_millions",
        y="avg_score",
        scatter_kws={"alpha": 0.35, "s": 24},
        line_kws={"linewidth": 2},
        ax=axes[0],
    )
    axes[0].set_title("Viewership vs avg judge score (season-week mean)")
    axes[0].set_xlabel("Viewers (millions)")
    axes[0].set_ylabel("Avg judge score")

    sns.regplot(
        data=g,
        x="viewers_millions",
        y="total_score",
        scatter_kws={"alpha": 0.35, "s": 24},
        line_kws={"linewidth": 2},
        ax=axes[1],
    )
    axes[1].set_title("Viewership vs total judge score (season-week mean)")
    axes[1].set_xlabel("Viewers (millions)")
    axes[1].set_ylabel("Total judge score")

    fig.tight_layout()
    save_figure(fig, out_dir, "viewers_vs_scores_reg", formats)
    plt.close(fig)


def plot_elimination_probability_by_rank(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.dropna(subset=["weekly_rank", "eliminated_this_week"]).copy()
    df["weekly_rank_int"] = pd.to_numeric(df["weekly_rank"], errors="coerce").round().astype("Int64")
    agg = (
        df.groupby("weekly_rank_int", as_index=False)["eliminated_this_week"]
        .mean()
        .rename(columns={"eliminated_this_week": "p_eliminated"})
        .dropna()
    )
    if agg.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.lineplot(data=agg, x="weekly_rank_int", y="p_eliminated", marker="o", linewidth=2.0, ax=ax)
    ax.set_title("Empirical elimination probability vs judges rank")
    ax.set_xlabel("Weekly judges rank (rounded; 1 = best)")
    ax.set_ylabel("P(eliminated this week)")
    fig.tight_layout()
    save_figure(fig, out_dir, "p_eliminated_vs_weekly_rank", formats)
    plt.close(fig)


def plot_avg_score_season_week_heatmap(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    df = features.dropna(subset=["avg_score"]).copy()
    piv = df.pivot_table(index="season", columns="week", values="avg_score", aggfunc="mean")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(
        piv.sort_index(),
        cmap="rocket",
        cbar_kws={"label": "Avg judge score"},
        ax=ax,
    )
    ax.set_title("Avg judge score heatmap (season x week)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Season")
    fig.tight_layout()
    save_figure(fig, out_dir, "avg_score_heatmap_season_week", formats)
    plt.close(fig)


def plot_survival_ecdf(features: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    # One row per contestant-season
    base = features.groupby(["season", "celebrity_name"], as_index=False).agg(
        eliminated_week=("eliminated_week", "first"),
        placement=("placement", "first"),
        celebrity_industry=("celebrity_industry", "first"),
    )
    base = base.dropna(subset=["eliminated_week"]).copy()
    base["eliminated_week"] = pd.to_numeric(base["eliminated_week"], errors="coerce")
    base = base[base["eliminated_week"].notna()].copy()
    base.loc[base["eliminated_week"] >= 90, "eliminated_week"] = np.nan  # winners/finalists encoded as 99
    base = base.dropna(subset=["eliminated_week"]).copy()
    if base.empty:
        return

    base["industry_top"] = base["celebrity_industry"].where(
        base["celebrity_industry"].isin(_top_categories(base["celebrity_industry"], n=6)),
        other="Other",
    )

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.ecdfplot(data=base, x="eliminated_week", hue="industry_top", ax=ax)
    ax.set_title("ECDF of elimination week (by industry; winners excluded)")
    ax.set_xlabel("Eliminated week")
    ax.set_ylabel("ECDF")
    # seaborn adds legend automatically for hue
    fig.tight_layout()
    save_figure(fig, out_dir, "elimination_week_ecdf_by_industry", formats)
    plt.close(fig)


def plot_pairplot_key_vars(merged: pd.DataFrame, out_dir: Path, formats: list[str], sample_n: int = 1200) -> None:
    cols = [
        "avg_score",
        "total_score",
        "viewers_millions",
        "trend_name",
        "trend_show",
        "judges_percent",
        "weekly_rank",
    ]
    use = [c for c in cols if c in merged.columns]
    df = merged[use].dropna().copy()
    if df.empty:
        return
    if len(df) > sample_n:
        df = df.sample(sample_n, random_state=7)

    g = sns.pairplot(df, corner=True, diag_kind="hist", plot_kws={"alpha": 0.25, "s": 18})
    g.fig.suptitle("Pairplot of key variables (sampled)", y=1.02)
    save_figure(g.fig, out_dir, "pairplot_key_vars", formats)
    plt.close(g.fig)


def run_all_plots(data: dict[str, pd.DataFrame], out_dir: Path, formats: list[str], include_pairplot: bool) -> None:
    merged = data["merged"]
    features = data["features"]
    long_df = data["long"]
    ratings = data["ratings"]

    plot_numeric_correlation(merged, out_dir, formats)
    plot_missingness_trends_heatmap(merged, out_dir, formats)

    plot_ratings_by_season(ratings, out_dir, formats)
    plot_ratings_within_season(ratings, out_dir, formats)
    plot_trends_show_vs_ratings(merged, out_dir, formats)

    plot_contestant_count_by_season(features, out_dir, formats)
    plot_remaining_over_weeks(features, out_dir, formats)
    plot_elimination_counts(features, out_dir, formats)
    plot_num_judges_distribution(features, out_dir, formats)
    plot_num_judges_by_week(features, out_dir, formats)

    plot_score_distributions(features, out_dir, formats)
    plot_avg_score_by_week(features, out_dir, formats)
    plot_avg_score_by_season(features, out_dir, formats)
    plot_weekly_profiles_by_voting_method(features, out_dir, formats)
    plot_avg_score_season_week_heatmap(features, out_dir, formats)
    plot_judges_percent_distribution(features, out_dir, formats)
    plot_elimination_probability_by_rank(features, out_dir, formats)

    plot_outlier_rate(long_df, out_dir, formats)

    plot_bottom_two_vs_rank(merged, out_dir, formats)
    plot_trends_vs_scores(merged, out_dir, formats)
    plot_trend_ratio_vs_bottom_two(merged, out_dir, formats)
    plot_scores_vs_viewers(merged, out_dir, formats)

    plot_age_relationships(features, out_dir, formats)
    plot_industry_effects(features, out_dir, formats)
    plot_pro_dancer_effects(features, out_dir, formats)
    plot_survival_ecdf(features, out_dir, formats)

    if include_pairplot:
        plot_pairplot_key_vars(merged, out_dir, formats)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate DWTS visualizations using seaborn (research style).")
    p.add_argument("--project-dir", type=Path, default=Path("2026_MCM_C"), help="Path to 2026_MCM_C folder")
    p.add_argument("--out-dir", type=Path, default=None, help="Output dir for figures (default: <project>/figs/visualizations)")
    p.add_argument("--formats", type=str, default="png", help="Comma-separated formats: png,pdf,svg")
    p.add_argument("--include-pairplot", action="store_true", help="Generate pairplot (slower, large files)")
    p.add_argument("--raw-only", action="store_true", help="Only generate celebrity vs industry/age plots from raw CSV (no processed data needed)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_research_style()

    project_dir = args.project_dir
    processed_dir = project_dir / "data" / "processed"
    raw_csv = project_dir / "data" / "raw" / "2026_MCM_Problem_C_Data.csv"
    figs_dir = args.out_dir or (project_dir / "figs" / "visualizations")
    formats = [s.strip() for s in args.formats.split(",") if s.strip()]
    out_dir = ensure_dir(figs_dir)

    # 从原始数据绘制 celebrity vs 职业、celebrity vs 年龄分段
    if raw_csv.exists():
        raw_df = load_raw_contestants(raw_csv)
        plot_celebrity_by_industry(raw_df, out_dir, formats)
        plot_celebrity_by_age_segment(raw_df, out_dir, formats)

    if args.raw_only:
        return

    paths = DataPaths(processed_dir=processed_dir, figs_dir=out_dir)
    if not paths.processed_dir.exists():
        raise FileNotFoundError(f"Processed directory not found: {paths.processed_dir}. Run src/date_preprocess.py first.")

    data = load_processed(paths)
    run_all_plots(data, paths.figs_dir, formats, include_pairplot=args.include_pairplot)


if __name__ == "__main__":
    main()
