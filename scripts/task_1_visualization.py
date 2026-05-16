"""
Task 1 visualizations (research-style) based on outputs from:
  - 2026_MCM_C/src/task1.py

Reads:
  2026_MCM_C/data/processed/
Writes figures to:
  2026_MCM_C/figs/visualizations/task1/

Run:
  python task_1_visualization.py --project-dir 2026_MCM_C

Examples:
  python task_1_visualization.py --project-dir 2026_MCM_C --seasons 1,3,28 --formats png,pdf
  python task_1_visualization.py --project-dir 2026_MCM_C --seasons all --top-k 8
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.dont_write_bytecode = True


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
            "savefig.dpi": 350,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.titlepad": 10,
            "axes.labelpad": 6,
            "legend.frameon": False,
            "axes.formatter.useoffset": False,
        },
    )


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_figure(fig: plt.Figure, out_dir: Path, name: str, formats: Iterable[str]) -> None:
    out_dir = ensure_dir(out_dir)
    for fmt in formats:
        fig.savefig(out_dir / f"{name}.{fmt}", bbox_inches="tight")


def _read_csv(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, na_values=["NA", "N/A", ""])


def _safe_read_csv(p: Path) -> Optional[pd.DataFrame]:
    if not p.exists():
        return None
    return _read_csv(p)


def _as_int(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    return df


def _rank_desc(values: np.ndarray, names: list[str]) -> dict[str, int]:
    values = np.asarray(values, dtype=float)
    order = np.lexsort((np.array(names, dtype=object), -values))
    return {names[i]: int(r) for r, i in enumerate(order, start=1)}


def load_task1_outputs(paths: DataPaths) -> dict[str, pd.DataFrame]:
    processed = paths.processed_dir
    d: dict[str, pd.DataFrame] = {}

    req = [
        processed / "contestants_features.csv",
        processed / "task1_fan_share_final.csv",
    ]
    missing = [p for p in req if not p.exists()]
    if missing:
        msg = "Missing required processed files. Run `python 2026_MCM_C/src/task1.py` first.\n"
        msg += "\n".join([f"- {p}" for p in missing])
        raise SystemExit(msg)

    d["features"] = _read_csv(processed / "contestants_features.csv")
    _b2 = _safe_read_csv(processed / "bottom_two_parsed.csv")
    d["bottom_two"] = _b2 if _b2 is not None else pd.DataFrame(columns=["season", "week", "celebrity_name"])
    d["fan_share_final"] = _read_csv(processed / "task1_fan_share_final.csv")
    _fv = _safe_read_csv(processed / "task1_fan_votes_perf.csv")
    d["fan_votes"] = _fv if _fv is not None else pd.DataFrame()
    _summary = _safe_read_csv(processed / "task1_summary_report.csv")
    d["summary"] = _summary if _summary is not None else pd.DataFrame()
    _mc = _safe_read_csv(processed / "task1_model_comparison.csv")
    d["model_comparison"] = _mc if _mc is not None else pd.DataFrame()

    for k in ["features", "bottom_two", "fan_share_final", "fan_votes", "summary", "model_comparison"]:
        if not d[k].empty:
            d[k] = _as_int(d[k], ["season", "week"])

    unc = []
    for p in sorted(processed.glob("task1_uncertainty_*.csv")):
        df = _read_csv(p)
        if "model" not in df.columns:
            df["model"] = p.stem.replace("task1_uncertainty_", "")
        unc.append(df)
    d["uncertainty_raw"] = pd.concat(unc, ignore_index=True) if unc else pd.DataFrame()
    if not d["uncertainty_raw"].empty:
        d["uncertainty_raw"] = _as_int(d["uncertainty_raw"], ["season", "week"])

    return d


def normalize_uncertainty(unc_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize uncertainty files into common columns:
      season, week, celebrity_name, model, lower, upper, width, std (optional)
    """
    if unc_raw.empty:
        return pd.DataFrame(columns=["season", "week", "celebrity_name", "model", "lower", "upper", "width", "std"])

    df = unc_raw.copy()
    df["model"] = df["model"].astype(str)

    out_frames = []
    for model, g in df.groupby("model", dropna=False):
        gg = g.copy()
        if {"f_min", "f_max"}.issubset(gg.columns):
            gg["lower"] = pd.to_numeric(gg["f_min"], errors="coerce")
            gg["upper"] = pd.to_numeric(gg["f_max"], errors="coerce")
            gg["width"] = gg["upper"] - gg["lower"]
            gg["std"] = np.nan
        elif {"fan_share_p05", "fan_share_p95"}.issubset(gg.columns):
            gg["lower"] = pd.to_numeric(gg["fan_share_p05"], errors="coerce")
            gg["upper"] = pd.to_numeric(gg["fan_share_p95"], errors="coerce")
            gg["width"] = gg["upper"] - gg["lower"]
            gg["std"] = pd.to_numeric(gg.get("fan_share_std", np.nan), errors="coerce")
        else:
            continue
        keep = ["season", "week", "celebrity_name", "model", "lower", "upper", "width", "std"]
        out_frames.append(gg[keep].copy())

    if not out_frames:
        return pd.DataFrame(columns=["season", "week", "celebrity_name", "model", "lower", "upper", "width", "std"])

    out = pd.concat(out_frames, ignore_index=True)
    out = out.dropna(subset=["season", "week", "celebrity_name", "model"])
    return out


def compute_weekly_elimination_diagnostics(
    features: pd.DataFrame,
    bottom_two: pd.DataFrame,
    fan_share_final: pd.DataFrame,
) -> pd.DataFrame:
    """
    Recompute per-week diagnostics for the FINAL model estimates, mirroring task1.py logic:
      - percentage-based: S = judges_percent + fan_share (lower = worse)
      - rank-based: R = judges_rank + fan_rank (higher = worse)
    """
    base = features.merge(
        fan_share_final[["season", "week", "celebrity_name", "fan_share", "model", "voting_method"]],
        on=["season", "week", "celebrity_name"],
        how="left",
        suffixes=("", "_pred"),
    )
    base["voting_method"] = base["voting_method"].fillna(base.get("voting_method_pred"))

    b2 = bottom_two.copy()
    b2 = b2.dropna(subset=["season", "week", "celebrity_name"])
    b2g = b2.groupby(["season", "week"])["celebrity_name"].apply(list).reset_index(name="bottom_two_obs")

    rows = []
    for (season, week), dfw in base.groupby(["season", "week"]):
        dfw = dfw[(dfw.get("active_this_week", 0) == 1)].copy()
        if dfw.empty:
            continue
        actual_elim = sorted(dfw[dfw.get("eliminated_this_week", 0) == 1]["celebrity_name"].dropna().unique().tolist())
        if not actual_elim:
            continue
        n_elim = len(actual_elim)

        voting_method = str(dfw["voting_method"].dropna().mode().iloc[0]) if dfw["voting_method"].notna().any() else "unknown"
        model = str(dfw["model"].dropna().mode().iloc[0]) if "model" in dfw.columns and dfw["model"].notna().any() else "final"

        out = {
            "season": int(season),
            "week": int(week),
            "model": model,
            "voting_method": voting_method,
            "n_active": int(dfw["celebrity_name"].nunique()),
            "n_elim": int(n_elim),
            "actual_elim": "|".join(actual_elim),
            "elim_rank_worst_is_1": np.nan,
            "margin": np.nan,
            "pred_elim_set_match": np.nan,
            "pred_bottom2_set_match": np.nan,
            "elim_in_pred_bottom2": np.nan,
            "judges_save_pred_elim_correct": np.nan,
        }

        if voting_method == "percentage-based":
            dfw = dfw.dropna(subset=["fan_share", "judges_percent"]).copy()
            if dfw.empty:
                rows.append(out)
                continue
            dfw["S"] = pd.to_numeric(dfw["judges_percent"], errors="coerce") + pd.to_numeric(dfw["fan_share"], errors="coerce")
            dfw = dfw.dropna(subset=["S"]).copy()
            df_sorted = dfw.sort_values(["S", "celebrity_name"], ascending=[True, True])
            pred_elim = df_sorted.head(n_elim)["celebrity_name"].tolist()
            out["pred_elim_set_match"] = float(set(pred_elim) == set(actual_elim))

            rank_worst = {name: int(r) for r, name in enumerate(df_sorted["celebrity_name"].tolist(), start=1)}  # 1=worst
            out["elim_rank_worst_is_1"] = rank_worst.get(actual_elim[0], np.nan)

            if len(df_sorted) >= 2:
                worst_S = float(df_sorted.iloc[0]["S"])
                second_worst_S = float(df_sorted.iloc[1]["S"])
                out["margin"] = second_worst_S - worst_S
        else:
            dfw = dfw.dropna(subset=["fan_share", "judges_rank"]).copy()
            if dfw.empty:
                rows.append(out)
                continue
            names = dfw["celebrity_name"].astype(str).tolist()
            fvals = pd.to_numeric(dfw["fan_share"], errors="coerce").to_numpy(dtype=float)
            rF = _rank_desc(fvals, names)
            dfw["fan_rank"] = dfw["celebrity_name"].map(rF).astype(float)
            dfw["R"] = pd.to_numeric(dfw["judges_rank"], errors="coerce") + pd.to_numeric(dfw["fan_rank"], errors="coerce")
            dfw = dfw.dropna(subset=["R"]).copy()

            df_wr = dfw.sort_values(["R", "celebrity_name"], ascending=[False, True])  # worst first

            if 28 <= int(season) <= 31:
                b2_obs = (
                    b2g[(b2g["season"] == int(season)) & (b2g["week"] == int(week))]["bottom_two_obs"].iloc[0]
                    if ((b2g["season"] == int(season)) & (b2g["week"] == int(week))).any()
                    else []
                )
                if len(b2_obs) >= 2:
                    pred_b2 = df_wr.head(2)["celebrity_name"].tolist()
                    out["pred_bottom2_set_match"] = float(set(pred_b2) == set(b2_obs[:2]))
                    out["elim_in_pred_bottom2"] = float(any(e in pred_b2 for e in actual_elim))

                    js = dfw[dfw["celebrity_name"].isin(pred_b2)].copy()
                    if len(js) == 2 and js["judges_rank"].notna().all():
                        pred_elim = (
                            js.sort_values(["judges_rank", "celebrity_name"], ascending=[False, True])
                            .head(1)["celebrity_name"]
                            .iloc[0]
                        )
                        out["judges_save_pred_elim_correct"] = float(pred_elim in actual_elim)
            else:
                pred_elim = df_wr.head(n_elim)["celebrity_name"].tolist()
                out["pred_elim_set_match"] = float(set(pred_elim) == set(actual_elim))

            rank_worst = {name: int(r) for r, name in enumerate(df_wr["celebrity_name"].tolist(), start=1)}  # 1=worst
            out["elim_rank_worst_is_1"] = rank_worst.get(actual_elim[0], np.nan)

            if len(df_wr) >= 2:
                worst_R = float(df_wr.iloc[0]["R"])
                second_worst_R = float(df_wr.iloc[1]["R"])
                out["margin"] = worst_R - second_worst_R

        rows.append(out)

    return pd.DataFrame(rows)


def plot_model_comparison(model_comp: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    if model_comp.empty:
        return

    df = model_comp.copy()
    for c in ["avg_elimination_hit_rate", "std_elimination_hit_rate", "avg_kendall_tau", "avg_f_width"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    df1 = df.dropna(subset=["avg_elimination_hit_rate"]).sort_values("avg_elimination_hit_rate", ascending=False)
    if df1.empty:
        plt.close(fig)
        return
    sns.barplot(data=df1, x="model", y="avg_elimination_hit_rate", ax=ax, color=sns.color_palette("colorblind")[0])
    ax.set_title("Model comparison: average elimination consistency (higher is better)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Avg elimination hit rate")
    ax.tick_params(axis="x", labelrotation=25)
    for i, r in enumerate(df1.itertuples(index=False)):
        std = getattr(r, "std_elimination_hit_rate", np.nan)
        if np.isfinite(std):
            ax.errorbar(i, r.avg_elimination_hit_rate, yerr=std, fmt="none", ecolor="k", elinewidth=1, capsize=3, alpha=0.7)
        n_seasons = int(getattr(r, "n_seasons", 0) or 0)
        ax.text(i, float(r.avg_elimination_hit_rate) + 0.015, f"n={n_seasons}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, min(1.05, float(df1["avg_elimination_hit_rate"].max() + 0.12)))
    fig.tight_layout()
    save_figure(fig, out_dir, "model_comparison_elimination_hit_rate", formats)
    plt.close(fig)

    if "avg_f_width" in df.columns and df["avg_f_width"].notna().any():
        fig, ax = plt.subplots(figsize=(10, 4.2))
        df2 = df.dropna(subset=["avg_f_width"]).sort_values("avg_f_width", ascending=True)
        sns.barplot(data=df2, x="model", y="avg_f_width", ax=ax, color=sns.color_palette("colorblind")[2])
        ax.set_title("Model comparison: average uncertainty width (fan share interval)")
        ax.set_xlabel("Model")
        ax.set_ylabel("Avg interval width (lower is better)")
        ax.tick_params(axis="x", labelrotation=25)
        for i, r in enumerate(df2.itertuples(index=False)):
            n_seasons = int(getattr(r, "n_seasons", 0) or 0)
            ax.text(i, float(r.avg_f_width) + 0.02, f"n={n_seasons}", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        save_figure(fig, out_dir, "model_comparison_uncertainty_width", formats)
        plt.close(fig)

    if "avg_kendall_tau" in df.columns and df["avg_kendall_tau"].notna().any():
        fig, ax = plt.subplots(figsize=(10, 4.2))
        df3 = df.dropna(subset=["avg_kendall_tau"]).sort_values("avg_kendall_tau", ascending=False)
        sns.barplot(data=df3, x="model", y="avg_kendall_tau", ax=ax, color=sns.color_palette("colorblind")[4])
        ax.set_title("Model comparison: average Kendall's tau vs final placement")
        ax.set_xlabel("Model")
        ax.set_ylabel("Avg Kendall's tau (higher is better)")
        ax.tick_params(axis="x", labelrotation=25)
        ax.axhline(0, color="k", linewidth=1, alpha=0.5)
        fig.tight_layout()
        save_figure(fig, out_dir, "model_comparison_kendall_tau", formats)
        plt.close(fig)


def plot_season_model_heatmaps(summary: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    if summary.empty:
        return

    df = summary.copy()
    df["model"] = df["model"].astype(str)
    df = _as_int(df, ["season"])

    for metric, title, cmap in [
        ("elimination_hit_rate", "Elimination hit rate by season & model", "viridis"),
        ("kendall_tau", "Kendall's tau by season & model", "vlag"),
        ("avg_f_width", "Avg uncertainty width (fan share) by season & model", "mako"),
    ]:
        if metric not in df.columns:
            continue
        tmp = df.copy()
        tmp[metric] = pd.to_numeric(tmp[metric], errors="coerce")
        piv = tmp.pivot_table(index="season", columns="model", values=metric, aggfunc="mean").sort_index()
        if piv.empty:
            continue

        fig, ax = plt.subplots(figsize=(10, 9))
        sns.heatmap(
            piv,
            cmap=cmap,
            vmin=0.0 if metric in {"elimination_hit_rate", "avg_f_width"} else None,
            vmax=1.0 if metric == "elimination_hit_rate" else None,
            center=0.0 if metric == "kendall_tau" else None,
            linewidths=0.4,
            linecolor="white",
            cbar_kws={"shrink": 0.8, "label": metric},
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Model")
        ax.set_ylabel("Season")
        fig.tight_layout()
        save_figure(fig, out_dir, f"heatmap_{metric}_season_model", formats)
        plt.close(fig)


def plot_uncertainty_overview(unc: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    if unc.empty:
        return

    df = unc.copy()
    df["width"] = pd.to_numeric(df["width"], errors="coerce")
    df = df.dropna(subset=["width", "model", "season", "week"])
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    order = df.groupby("model")["width"].mean().sort_values(ascending=True).index.tolist()
    sns.violinplot(
        data=df,
        x="model",
        y="width",
        order=order,
        cut=0,
        inner="quartile",
        linewidth=1,
        ax=ax,
    )
    ax.set_title("Uncertainty distribution: fan-share interval width (by model)")
    ax.set_xlabel("Model")
    ax.set_ylabel("Interval width")
    ax.tick_params(axis="x", labelrotation=25)
    fig.tight_layout()
    save_figure(fig, out_dir, "uncertainty_width_violin_by_model", formats)
    plt.close(fig)

    # Season-week mean width heatmap (per model)
    for model in sorted(df["model"].dropna().unique().tolist()):
        g = df[df["model"] == model].copy()
        if g.empty:
            continue
        sw = g.groupby(["season", "week"], as_index=False)["width"].mean()
        piv = sw.pivot(index="season", columns="week", values="width").sort_index()
        if piv.empty:
            continue
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(
            piv,
            cmap="mako",
            linewidths=0.2,
            linecolor="white",
            cbar_kws={"shrink": 0.8, "label": "Mean interval width"},
            ax=ax,
        )
        ax.set_title(f"Uncertainty heatmap (season x week): mean width — {model}")
        ax.set_xlabel("Week")
        ax.set_ylabel("Season")
        fig.tight_layout()
        save_figure(fig, out_dir, f"uncertainty_width_heatmap_{model}", formats)
        plt.close(fig)


def plot_vote_volume_overview(fan_votes: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    if fan_votes.empty:
        return

    df = fan_votes.copy()
    df = _as_int(df, ["season", "week"])
    for c in ["fan_votes_low", "fan_votes_mid", "fan_votes_high", "total_votes_mid_perf"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "fan_votes_mid" in df.columns and df["fan_votes_mid"].notna().any():
        prof = (
            df.groupby("week", as_index=False)["fan_votes_mid"]
            .agg(mean="mean", p10=lambda s: float(np.nanquantile(s, 0.10)), p90=lambda s: float(np.nanquantile(s, 0.90)))
            .dropna()
        )
        fig, ax = plt.subplots(figsize=(10.5, 4.2))
        sns.lineplot(data=prof, x="week", y="mean", marker="o", linewidth=2.0, ax=ax)
        ax.fill_between(prof["week"], prof["p10"], prof["p90"], alpha=0.20, color=sns.color_palette("colorblind")[0], label="P10–P90")
        ax.set_title("Estimated fan votes (mid): cross-season week profile")
        ax.set_xlabel("Week")
        ax.set_ylabel("Fan votes (mid estimate)")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.legend(loc="best")
        fig.tight_layout()
        save_figure(fig, out_dir, "fan_votes_mid_week_profile", formats)
        plt.close(fig)

    if "total_votes_mid_perf" in df.columns and df["total_votes_mid_perf"].notna().any():
        tv = df.drop_duplicates(subset=["season", "week"])[["season", "week", "total_votes_mid_perf"]].copy()
        tv = tv.dropna()
        fig, ax = plt.subplots(figsize=(11, 4.2))
        sns.lineplot(data=tv, x="week", y="total_votes_mid_perf", estimator="mean", errorbar=("ci", 95), linewidth=2.0, ax=ax)
        ax.set_title("Estimated total votes (mid): mean across seasons (±95% CI)")
        ax.set_xlabel("Week")
        ax.set_ylabel("Total votes (mid estimate)")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        fig.tight_layout()
        save_figure(fig, out_dir, "total_votes_mid_week_profile", formats)
        plt.close(fig)


def plot_final_model_consistency(diag: pd.DataFrame, out_dir: Path, formats: list[str]) -> None:
    if diag.empty:
        return

    df = diag.copy()
    df["elim_rank_worst_is_1"] = pd.to_numeric(df["elim_rank_worst_is_1"], errors="coerce")
    df["margin"] = pd.to_numeric(df["margin"], errors="coerce")

    d1 = df.dropna(subset=["elim_rank_worst_is_1"]).copy()
    if not d1.empty:
        fig, ax = plt.subplots(figsize=(10, 4.2))
        max_rank = int(np.nanquantile(d1["elim_rank_worst_is_1"], 0.99))
        bins = np.arange(0.5, max_rank + 1.5, 1.0)
        sns.histplot(d1, x="elim_rank_worst_is_1", bins=bins, stat="probability", ax=ax, color=sns.color_palette("colorblind")[1])
        p_rank1 = float((d1["elim_rank_worst_is_1"] == 1).mean())
        ax.axvline(1, color="k", linewidth=1, alpha=0.6)
        ax.set_title(f"Final model consistency: eliminated contestant rank (worst=1), P(rank=1)={p_rank1:.2%}")
        ax.set_xlabel("Predicted rank of eliminated contestant (1=worst)")
        ax.set_ylabel("Probability")
        fig.tight_layout()
        save_figure(fig, out_dir, "final_model_eliminated_rank_hist", formats)
        plt.close(fig)

    d2 = df.dropna(subset=["margin", "voting_method"]).copy()
    if not d2.empty:
        fig, ax = plt.subplots(figsize=(10, 4.2))
        sns.kdeplot(data=d2, x="margin", hue="voting_method", common_norm=False, linewidth=2, ax=ax)
        ax.axvline(0, color="k", linewidth=1, alpha=0.5)
        ax.set_title("Final model: elimination margin distribution (bigger = more separation)")
        ax.set_xlabel("Margin (second-worst minus worst; definition depends on voting method)")
        ax.set_ylabel("Density")
        fig.tight_layout()
        save_figure(fig, out_dir, "final_model_elimination_margin_kde", formats)
        plt.close(fig)

    js = df[(df["season"].between(28, 31))].copy()
    if not js.empty and js["pred_bottom2_set_match"].notna().any():
        fig, ax = plt.subplots(figsize=(10.5, 3.8))
        tmp = js.copy()
        for c in ["pred_bottom2_set_match", "elim_in_pred_bottom2", "judges_save_pred_elim_correct"]:
            tmp[c] = pd.to_numeric(tmp[c], errors="coerce")
        agg = tmp.groupby("season", as_index=False)[["pred_bottom2_set_match", "elim_in_pred_bottom2", "judges_save_pred_elim_correct"]].mean()
        agg_m = agg.melt(id_vars=["season"], var_name="metric", value_name="rate")
        sns.barplot(data=agg_m, x="season", y="rate", hue="metric", ax=ax)
        ax.set_title("Judges' Save seasons (28–31): bottom-2 & judges-save consistency (final model)")
        ax.set_xlabel("Season")
        ax.set_ylabel("Rate")
        ax.set_ylim(0, 1.05)
        ax.legend(title="", loc="lower right")
        fig.tight_layout()
        save_figure(fig, out_dir, "final_model_judges_save_accuracy", formats)
        plt.close(fig)


def _season_contestant_order(df_season: pd.DataFrame) -> list[str]:
    tmp = df_season.dropna(subset=["celebrity_name"]).copy()
    if "placement" in tmp.columns and tmp["placement"].notna().any():
        last = (
            tmp.sort_values(["week"])
            .groupby("celebrity_name", as_index=False)
            .agg(placement=("placement", "min"))
            .sort_values(["placement", "celebrity_name"])
        )
        return last["celebrity_name"].tolist()
    if "fan_share" in tmp.columns and tmp["fan_share"].notna().any():
        m = tmp.groupby("celebrity_name", as_index=False)["fan_share"].mean().sort_values(["fan_share", "celebrity_name"], ascending=[False, True])
        return m["celebrity_name"].tolist()
    return sorted(tmp["celebrity_name"].astype(str).unique().tolist())


def plot_season_share_heatmap(
    features: pd.DataFrame,
    fan_share_final: pd.DataFrame,
    season: int,
    out_dir: Path,
    formats: list[str],
) -> None:
    df = features.merge(
        fan_share_final[["season", "week", "celebrity_name", "fan_share", "model"]],
        on=["season", "week", "celebrity_name"],
        how="left",
    )
    df = df[df["season"] == int(season)].copy()
    if df.empty:
        return
    df = _as_int(df, ["week"])
    df["fan_share"] = pd.to_numeric(df["fan_share"], errors="coerce")

    order = _season_contestant_order(df)
    piv = df.pivot_table(index="celebrity_name", columns="week", values="fan_share", aggfunc="mean").reindex(order)
    if piv.empty:
        return

    fig, ax = plt.subplots(figsize=(12, max(4.5, 0.22 * len(order))))
    vmax = float(np.nanquantile(piv.to_numpy(), 0.98)) if np.isfinite(np.nanquantile(piv.to_numpy(), 0.98)) else 1.0
    sns.heatmap(
        piv,
        cmap="rocket_r",
        vmin=0.0,
        vmax=max(0.2, min(1.0, vmax)),
        linewidths=0.15,
        linecolor="white",
        cbar_kws={"shrink": 0.6, "label": "Estimated fan vote share"},
        ax=ax,
    )
    ax.tick_params(axis="y", labelsize=7 if len(order) >= 22 else 8)
    ax.tick_params(axis="x", labelsize=9)

    model = str(df["model"].dropna().mode().iloc[0]) if df["model"].notna().any() else "final"
    voting_method = str(df["voting_method"].dropna().mode().iloc[0]) if "voting_method" in df.columns and df["voting_method"].notna().any() else "unknown"
    ax.set_title(f"Season {season}: estimated fan-vote share heatmap (final model = {model}, {voting_method})")
    ax.set_xlabel("Week")
    ax.set_ylabel("Contestant")

    # Mark elimination week with an "X"
    if "eliminated_week" in df.columns and df["eliminated_week"].notna().any():
        elim_week = df.groupby("celebrity_name", as_index=False)["eliminated_week"].min().dropna()
        elim_map = {r.celebrity_name: int(r.eliminated_week) for r in elim_week.itertuples(index=False) if pd.notna(r.eliminated_week)}
        weeks = list(piv.columns.astype(int))
        week_to_x = {w: i for i, w in enumerate(weeks)}
        name_to_y = {name: i for i, name in enumerate(piv.index.astype(str))}
        xs, ys = [], []
        for name, w in elim_map.items():
            if str(name) not in name_to_y or int(w) not in week_to_x:
                continue
            xs.append(week_to_x[int(w)] + 0.5)
            ys.append(name_to_y[str(name)] + 0.5)
        if xs:
            ax.scatter(xs, ys, marker="x", s=40, color="black", linewidths=1.2, alpha=0.8)
            ax.text(0.99, 1.01, "X = eliminated week", transform=ax.transAxes, ha="right", va="bottom", fontsize=9)

    fig.tight_layout()
    save_figure(fig, out_dir, f"season_{season:02d}_fan_share_heatmap", formats)
    plt.close(fig)


def plot_season_topk_trajectories(
    features: pd.DataFrame,
    bottom_two: pd.DataFrame,
    fan_votes: pd.DataFrame,
    fan_share_final: pd.DataFrame,
    unc_norm: pd.DataFrame,
    season: int,
    top_k: int,
    out_dir: Path,
    formats: list[str],
) -> None:
    df = features.merge(
        fan_share_final[["season", "week", "celebrity_name", "fan_share", "model"]],
        on=["season", "week", "celebrity_name"],
        how="left",
    )
    df = df[df["season"] == int(season)].copy()
    if df.empty:
        return
    df = _as_int(df, ["week"])
    df["fan_share"] = pd.to_numeric(df["fan_share"], errors="coerce")

    order = _season_contestant_order(df)
    top = order[: int(max(1, top_k))]
    plot_df = df[df["celebrity_name"].isin(top) & (df.get("active_this_week", 0) == 1)].copy()
    plot_df = plot_df.dropna(subset=["fan_share", "week"])
    if plot_df.empty:
        return

    model = str(df["model"].dropna().mode().iloc[0]) if df["model"].notna().any() else "final"
    voting_method = str(df["voting_method"].dropna().mode().iloc[0]) if "voting_method" in df.columns and df["voting_method"].notna().any() else "unknown"

    elim_weeks = (
        df[df.get("eliminated_this_week", 0) == 1]
        .groupby("week", as_index=False)["celebrity_name"]
        .nunique()
        .rename(columns={"celebrity_name": "n_elim"})
    )
    double_weeks = elim_weeks[elim_weeks["n_elim"] >= 2]["week"].astype(int).tolist()

    fig, ax = plt.subplots(figsize=(10.8, 4.6))
    sns.lineplot(
        data=plot_df.sort_values(["week"]),
        x="week",
        y="fan_share",
        hue="celebrity_name",
        marker="o",
        linewidth=2.0,
        ax=ax,
    )
    ax.set_title(f"Season {season}: top-{len(top)} fan-share trajectories (final model = {model})")
    ax.set_xlabel("Week")
    ax.set_ylabel("Estimated fan vote share")

    # Mark eliminations among the plotted contestants
    if "eliminated_this_week" in plot_df.columns:
        elim_pts = plot_df[plot_df["eliminated_this_week"] == 1].copy()
        if not elim_pts.empty:
            ax.scatter(
                elim_pts["week"],
                elim_pts["fan_share"],
                marker="X",
                s=90,
                color="crimson",
                edgecolor="white",
                linewidth=0.7,
                zorder=6,
            )
            for r in elim_pts.itertuples(index=False):
                try:
                    ax.annotate(
                        "Elim",
                        xy=(float(r.week), float(r.fan_share)),
                        xytext=(6, -8),
                        textcoords="offset points",
                        fontsize=8,
                        color="crimson",
                        alpha=0.9,
                    )
                except Exception:
                    pass

    if double_weeks:
        for w in double_weeks:
            ax.axvspan(w - 0.5, w + 0.5, color="grey", alpha=0.10, linewidth=0)
        ax.text(0.01, 0.98, "shaded = multi-elimination week", transform=ax.transAxes, ha="left", va="top", fontsize=9)

    if voting_method != "percentage-based" and (28 <= int(season) <= 31) and not bottom_two.empty:
        b2 = bottom_two[(bottom_two["season"] == int(season))].copy()
        b2 = _as_int(b2, ["week"])
        b2 = b2[b2["celebrity_name"].isin(top)].dropna(subset=["week"])
        if not b2.empty:
            b2_map = b2.groupby("celebrity_name")["week"].apply(list).to_dict()
            palette = {line.get_label(): line.get_color() for line in ax.lines if line.get_label() in top}
            for name, weeks in b2_map.items():
                xs, ys = [], []
                for w in weeks:
                    v = plot_df[(plot_df["celebrity_name"] == name) & (plot_df["week"] == int(w))]["fan_share"]
                    if not v.empty:
                        xs.append(int(w))
                        ys.append(float(v.iloc[0]))
                if xs:
                    ax.scatter(xs, ys, marker="D", s=55, color=palette.get(name, "k"), edgecolor="white", linewidth=0.7, zorder=5)
            ax.text(0.99, 0.98, "◇ = bottom-two appearance", transform=ax.transAxes, ha="right", va="top", fontsize=9)

    ax.legend(title="", loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    save_figure(fig, out_dir, f"season_{season:02d}_top{len(top)}_fan_share_lines", formats)
    plt.close(fig)

    if not fan_votes.empty and "fan_votes_mid" in fan_votes.columns:
        fv = fan_votes[(fan_votes["season"] == int(season)) & (fan_votes["celebrity_name"].isin(top))].copy()
        fv = _as_int(fv, ["week"])
        fv["fan_votes_mid"] = pd.to_numeric(fv["fan_votes_mid"], errors="coerce")
        fv = fv.dropna(subset=["week", "fan_votes_mid"])
        if not fv.empty:
            fig, ax = plt.subplots(figsize=(10.8, 4.6))
            sns.lineplot(
                data=fv.sort_values(["week"]),
                x="week",
                y="fan_votes_mid",
                hue="celebrity_name",
                marker="o",
                linewidth=2.0,
                ax=ax,
            )
            ax.set_title(f"Season {season}: top-{len(top)} estimated fan votes (mid) — {model}")
            ax.set_xlabel("Week")
            ax.set_ylabel("Estimated fan votes (mid)")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            if "eliminated_this_week" in df.columns:
                elim_w = df[(df.get("eliminated_this_week", 0) == 1) & (df["celebrity_name"].isin(top))][["week", "celebrity_name"]].copy()
                elim_w = _as_int(elim_w, ["week"])
                if not elim_w.empty:
                    elim_fv = elim_w.merge(fv, on=["week", "celebrity_name"], how="inner")
                    if not elim_fv.empty:
                        ax.scatter(
                            elim_fv["week"],
                            elim_fv["fan_votes_mid"],
                            marker="X",
                            s=90,
                            color="crimson",
                            edgecolor="white",
                            linewidth=0.7,
                            zorder=6,
                        )
            ax.legend(title="", loc="center left", bbox_to_anchor=(1.02, 0.5))
            fig.tight_layout()
            save_figure(fig, out_dir, f"season_{season:02d}_top{len(top)}_fan_votes_mid_lines", formats)
            plt.close(fig)

    if not unc_norm.empty:
        u = unc_norm[(unc_norm["season"] == int(season)) & (unc_norm["model"] == model) & (unc_norm["celebrity_name"].isin(top))].copy()
        u = _as_int(u, ["week"])
        for c in ["lower", "upper", "width"]:
            u[c] = pd.to_numeric(u[c], errors="coerce")
        u = u.dropna(subset=["week", "lower", "upper"])
        if not u.empty:
            fig, ax = plt.subplots(figsize=(10.8, 4.6))
            palette = sns.color_palette("colorblind", n_colors=len(top))
            color_map = {name: palette[i] for i, name in enumerate(top)}
            for name in top:
                series = plot_df[plot_df["celebrity_name"] == name].sort_values("week")[["week", "fan_share"]].dropna()
                if series.empty:
                    continue
                ui = u[u["celebrity_name"] == name].sort_values("week")
                ax.plot(series["week"], series["fan_share"], marker="o", linewidth=2.0, label=name, color=color_map[name])
                if not ui.empty:
                    ax.fill_between(ui["week"], ui["lower"], ui["upper"], alpha=0.18, color=color_map[name])

                    imax = ui["width"].idxmax() if ui["width"].notna().any() else None
                    if imax is not None and pd.notna(imax):
                        r = ui.loc[imax]
                        if pd.notna(r["week"]) and pd.notna(r["upper"]) and pd.notna(r["width"]):
                            ax.annotate(
                                f"max width={float(r['width']):.2f}",
                                xy=(float(r["week"]), float(r["upper"])),
                                xytext=(5, 6),
                                textcoords="offset points",
                                fontsize=8,
                                color=color_map[name],
                                alpha=0.9,
                            )

            ax.set_title(f"Season {season}: uncertainty bands for top-{len(top)} (model = {model})")
            ax.set_xlabel("Week")
            ax.set_ylabel("Fan share (line) with uncertainty band")
            ax.legend(title="", loc="center left", bbox_to_anchor=(1.02, 0.5))
            fig.tight_layout()
            save_figure(fig, out_dir, f"season_{season:02d}_top{len(top)}_fan_share_uncertainty", formats)
            plt.close(fig)


def plot_season_votes_heatmap(
    fan_votes: pd.DataFrame,
    features: pd.DataFrame,
    season: int,
    out_dir: Path,
    formats: list[str],
) -> None:
    if fan_votes.empty or "fan_votes_mid" not in fan_votes.columns:
        return

    df = fan_votes[fan_votes["season"] == int(season)].copy()
    if df.empty:
        return
    df = _as_int(df, ["week"])
    df["fan_votes_mid"] = pd.to_numeric(df["fan_votes_mid"], errors="coerce")
    df = df.dropna(subset=["week", "fan_votes_mid"])
    if df.empty:
        return

    feat_s = features[features["season"] == int(season)].copy()
    order = _season_contestant_order(feat_s.merge(df[["season", "week", "celebrity_name"]], on=["season", "week", "celebrity_name"], how="inner"))
    piv = df.pivot_table(index="celebrity_name", columns="week", values="fan_votes_mid", aggfunc="mean").reindex(order)
    if piv.empty:
        return

    data = np.log10(piv.clip(lower=1.0))
    fig, ax = plt.subplots(figsize=(12, max(4.5, 0.22 * len(order))))
    sns.heatmap(
        data,
        cmap="mako",
        linewidths=0.15,
        linecolor="white",
        cbar_kws={"shrink": 0.6, "label": "log10(fan votes, mid)"},
        ax=ax,
    )
    ax.tick_params(axis="y", labelsize=7 if len(order) >= 22 else 8)
    ax.tick_params(axis="x", labelsize=9)
    ax.set_title(f"Season {season}: estimated fan votes heatmap (mid, log scale)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Contestant")
    fig.tight_layout()
    save_figure(fig, out_dir, f"season_{season:02d}_fan_votes_mid_heatmap_log10", formats)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 1 visualization suite (seaborn research style)")
    ap.add_argument("--project-dir", type=str, default="2026_MCM_C", help="Project folder containing data/ and figs/")
    ap.add_argument("--processed-dir", type=str, default="", help="Override processed dir (default: <project-dir>/data/processed)")
    ap.add_argument("--figs-dir", type=str, default="", help="Override figs dir (default: <project-dir>/figs/visualizations/task1)")
    ap.add_argument("--formats", type=str, default="png", help="Comma-separated formats, e.g. png,pdf")
    ap.add_argument("--top-k", type=int, default=8, help="Top-K contestants for per-season line plots")
    ap.add_argument("--seasons", type=str, default="all", help="Comma-separated season list (e.g., 1,3,28) or 'all'")
    ap.add_argument("--per-season", type=str, default="heatmap,topk,votes,uncertainty", help="Comma-separated: heatmap,topk,votes,uncertainty")
    args = ap.parse_args()

    project_dir = Path(args.project_dir)
    processed_dir = Path(args.processed_dir) if args.processed_dir else (project_dir / "data" / "processed")
    figs_root = Path(args.figs_dir) if args.figs_dir else (project_dir / "figs" / "visualizations" / "task1")
    formats = [s.strip() for s in args.formats.split(",") if s.strip()]
    per_season = {s.strip().lower() for s in args.per_season.split(",") if s.strip()}

    set_research_style()

    paths = DataPaths(processed_dir=processed_dir, figs_dir=figs_root)
    out = load_task1_outputs(paths)

    features = out["features"]
    bottom_two = out["bottom_two"]
    fan_share_final = out["fan_share_final"]
    fan_votes = out["fan_votes"]

    unc_norm = normalize_uncertainty(out.get("uncertainty_raw", pd.DataFrame()))
    diag = compute_weekly_elimination_diagnostics(features, bottom_two, fan_share_final)

    plot_model_comparison(out.get("model_comparison", pd.DataFrame()), figs_root / "overview", formats)
    plot_season_model_heatmaps(out.get("summary", pd.DataFrame()), figs_root / "overview", formats)
    plot_uncertainty_overview(unc_norm, figs_root / "uncertainty", formats)
    plot_vote_volume_overview(fan_votes, figs_root / "votes", formats)
    plot_final_model_consistency(diag, figs_root / "consistency", formats)

    seasons_all = sorted(fan_share_final["season"].dropna().astype(int).unique().tolist()) if not fan_share_final.empty else []
    if args.seasons.strip().lower() == "all":
        seasons = seasons_all
    else:
        seasons = []
        for x in args.seasons.split(","):
            x = x.strip()
            if not x:
                continue
            try:
                seasons.append(int(x))
            except ValueError:
                continue
        seasons = [s for s in seasons if s in set(seasons_all)]

    for s in seasons:
        season_out = figs_root / "seasons"
        if "heatmap" in per_season:
            plot_season_share_heatmap(features, fan_share_final, season=s, out_dir=season_out, formats=formats)
        if "topk" in per_season or "uncertainty" in per_season:
            plot_season_topk_trajectories(
                features=features,
                bottom_two=bottom_two,
                fan_votes=fan_votes,
                fan_share_final=fan_share_final,
                unc_norm=unc_norm if "uncertainty" in per_season else pd.DataFrame(),
                season=s,
                top_k=int(args.top_k),
                out_dir=season_out,
                formats=formats,
            )
        if "votes" in per_season:
            plot_season_votes_heatmap(fan_votes, features, season=s, out_dir=season_out, formats=formats)

if __name__ == "__main__":
    main()
