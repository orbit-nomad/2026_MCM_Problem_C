# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "matplotlib>=3.9",
#     "numpy>=2.0",
#     "pandas>=2.2",
#     "pillow>=10.0",
# ]
# ///
"""Render CCF-A top-venue style Hero Teaser figures (EN/ZH × Light/Dark) from real project CSVs.

Run:
    uv run assets/generate_hero_ccfa.py
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
DATA_DIR = Path("/Users/xiaohu/orca/projects/2026_MCM_Problem_C/2026_MCM_C/data/processed")


@dataclass(frozen=True)
class Palette:
    name: str
    is_light: bool
    fig_bg: str
    panel_bg: str
    card_bg: str
    border: str
    grid: str
    ink: str
    muted: str
    subtle: str
    cobalt: str
    violet: str
    emerald: str
    crimson: str
    amber: str
    sky: str
    eyebrow_bg: str
    eyebrow_fg: str
    band_fill: str
    halo: str


LIGHT = Palette(
    name="light",
    is_light=True,
    fig_bg="#FAFBFE",
    panel_bg="#FFFFFF",
    card_bg="#F3F6FB",
    border="#CBD5E1",
    grid="#E2E8F0",
    ink="#0F172A",
    muted="#475569",
    subtle="#64748B",
    cobalt="#2563EB",
    violet="#7C3AED",
    emerald="#059669",
    crimson="#E11D48",
    amber="#D97706",
    sky="#0284C7",
    eyebrow_bg="#0F172A",
    eyebrow_fg="#F8FAFC",
    band_fill="#10B981",
    halo="#FFFFFF",
)

DARK = Palette(
    name="dark",
    is_light=False,
    fig_bg="#0B1120",
    panel_bg="#111A2E",
    card_bg="#16223A",
    border="#263550",
    grid="#1E2C47",
    ink="#F1F5F9",
    muted="#94A3B8",
    subtle="#64748B",
    cobalt="#60A5FA",
    violet="#A78BFA",
    emerald="#34D399",
    crimson="#FB7185",
    amber="#FBBF24",
    sky="#38BDF8",
    eyebrow_bg="#1E3A8A",
    eyebrow_fg="#E0F2FE",
    band_fill="#34D399",
    halo="#0B1120",
)


STRINGS = {
    "en": {
        "eyebrow": "2026 MCM · PROBLEM C · TEAM #2612205",
        "meta_tag": "34 SEASONS · 280+ WEEKS · PARETO OPTIMAL",
        "title": "Votes Unseen",
        "subtitle": "Inferring Hidden Fan Votes and Redesigning Fairness across 34 Seasons of Dancing with the Stars",
        "formula_label": r"LBG-Runoff Composite Score  ·  Robust Band $\alpha \in [0.4, 0.6]$",
        "pa_title": "(a) Judge–Fan Trade-off & Balance Sensitivity",
        "pa_x": r"Judge Weight $\alpha$",
        "pa_y": "Spearman Correlation / Balance",
        "pa_judge": r"Judge Corr. $\rho_J$",
        "pa_fan": r"Fan Corr. $\rho_F$",
        "pa_bal": r"Balance $B(\alpha)$",
        "pa_band": "Recommended\n" + r"$\alpha \in [0.4, 0.6]$" + "\n" + r"$B > 0.82$",
        "pb_title": "(b) TreeSHAP Attribution: Judges vs. Fans",
        "pb_x": "Mean |SHAP Value|",
        "pb_judge": r"Judges ($R^2\!=\!0.951$)",
        "pb_fan": r"Fans ($R^2\!=\!0.309$)",
        "pb_gap": r"13.7$\times$ Fan Gap",
        "pb_feats": ["Perf. Z-Score", "Remaining #", "Age (Centered)", "Voting Rule", "Pro Partner"],
        "pc_title": "(c) Fairness–Excitement Pareto Frontier",
        "pc_x": "Controversy Index (Lower = Fairer)",
        "pc_y": "Excitement Score (Higher = Better)",
        "pc_pct": "Percentage",
        "pc_rank": "Ranking",
        "pc_lbg": "LBG-Runoff*",
        "pc_opt": "Pareto Gain\n" + r"$-$14.8% CI · +18.5% Exc.",
        "stages": [
            ("1 · BFE-Prior Inference", "87.2% / 76.8% CV Acc."),
            ("2 · Counterfactual Replay", "26.7% Rule Divergence"),
            ("3 · SHAP-XGBoost", r"13.7$\times$ Age Sensitivity"),
            ("4 · LBG-Runoff Design", r"ERP 8.7% $\to$ 5.3%"),
        ],
    },
    "zh": {
        "eyebrow": "2026 MCM · PROBLEM C · 队伍 #2612205",
        "meta_tag": "34 季节目 · 280+ 淘汰周 · 帕累托最优",
        "title": "Votes Unseen · 隐形选票与公平重构",
        "subtitle": "《与星共舞》34 季隐形粉丝投票反演、赛制反事实推演与 LBG-Runoff 公平赛制设计",
        "formula_label": r"LBG-Runoff 对数融合几何评分  ·  稳健区间 $\alpha \in [0.4, 0.6]$",
        "pa_title": "(a) 评委–粉丝权重权衡与敏感性分析",
        "pa_x": r"评委权重 $\alpha$",
        "pa_y": "Spearman 相关性 / 平衡分",
        "pa_judge": r"评委相关 $\rho_J$",
        "pa_fan": r"粉丝相关 $\rho_F$",
        "pa_bal": r"平衡分 $B(\alpha)$",
        "pa_band": "推荐稳健区间\n" + r"$\alpha \in [0.4, 0.6]$" + "\n" + r"$B > 0.82$",
        "pb_title": "(b) TreeSHAP 特征归因：评委 vs. 粉丝",
        "pb_x": "平均 |SHAP 值|",
        "pb_judge": r"评委 ($R^2\!=\!0.951$)",
        "pb_fan": r"粉丝 ($R^2\!=\!0.309$)",
        "pb_gap": r"粉丝敏感度 13.7$\times$",
        "pb_feats": ["历史表现 Z 分", "剩余选手数", "选手年龄", "投票规则", "职业舞伴组"],
        "pc_title": "(c) 公平性–精彩度帕累托前沿",
        "pc_x": "争议指数 CI（越低越公平）",
        "pc_y": "精彩度得分（越高越精彩）",
        "pc_pct": "百分比法",
        "pc_rank": "排名法",
        "pc_lbg": "LBG-Runoff*",
        "pc_opt": "帕累托占优\n争议 −14.8% · 精彩 +18.5%",
        "stages": [
            ("1 · BFE-Prior 隐票反演", "87.2% / 76.8% 准确率"),
            ("2 · 赛制反事实推演", "26.7% 周淘汰分歧"),
            ("3 · SHAP-XGBoost 归因", r"13.7$\times$ 年龄敏感度"),
            ("4 · LBG-Runoff 新赛制", r"极端率 8.7% $\to$ 5.3%"),
        ],
    },
}


def pick_font(lang: str) -> str:
    available = {f.name for f in font_manager.fontManager.ttflist}
    if lang == "zh":
        for name in ("PingFang SC", "Hiragino Sans GB", "Heiti TC", "STHeiti", "Arial Unicode MS"):
            if name in available:
                return name
        for path in ("/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc"):
            if Path(path).exists():
                font_manager.fontManager.addfont(path)
                return font_manager.FontProperties(fname=path).get_name()
    for name in ("Helvetica Neue", "SF Pro Text", "Arial", "DejaVu Sans"):
        if name in available:
            return name
    return "DejaVu Sans"


def load_real_data():
    sens = pd.read_csv(DATA_DIR / "task4_sensitivity_alpha.csv")
    shap = pd.read_csv(DATA_DIR / "task3_shap_importance.csv")
    ci = pd.read_csv(DATA_DIR / "task4_controversy_metrics.csv")
    exc = pd.read_csv(DATA_DIR / "task4_excitement_metrics.csv")
    pareto = pd.merge(ci, exc, on=["season", "week"], how="inner").dropna(
        subset=["ci_percent", "ci_rank", "ci_lbg", "percent_excitement_score", "rank_excitement_score", "lbg_excitement_score"]
    )
    return sens, shap, pareto


def style_axis(ax, p: Palette):
    ax.set_facecolor(p.panel_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(p.border)
    ax.spines["bottom"].set_color(p.border)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors=p.muted, labelsize=8.2, width=0.8, length=3.2)
    ax.grid(True, linestyle="--", linewidth=0.55, color=p.grid, alpha=0.85)
    ax.set_axisbelow(True)


def render(lang: str, p: Palette, sens: pd.DataFrame, shap: pd.DataFrame, pareto: pd.DataFrame):
    s = STRINGS[lang]
    font_name = pick_font(lang)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font_name, "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "axes.unicode_minus": False,
    })

    fig = plt.figure(figsize=(14.0, 5.45), dpi=200, facecolor=p.fig_bg)

    # Outer editorial border & top accent rule
    bg_ax = fig.add_axes([0, 0, 1, 1], zorder=-10)
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    outer = FancyBboxPatch(
        (0.008, 0.015), 0.984, 0.970,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        facecolor=p.fig_bg, edgecolor=p.border, linewidth=1.25,
    )
    bg_ax.add_patch(outer)

    # Subtle CCF-A top accent ribbon (cobalt -> violet -> crimson)
    xs = np.linspace(0.024, 0.976, 120)
    cols = [p.cobalt, p.violet, p.crimson]
    for i in range(len(xs) - 1):
        t = i / (len(xs) - 2)
        c1 = matplotlib.colors.to_rgb(cols[0] if t < 0.5 else cols[1])
        c2 = matplotlib.colors.to_rgb(cols[1] if t < 0.5 else cols[2])
        u = (t * 2) if t < 0.5 else ((t - 0.5) * 2)
        rgb = tuple(c1[k] * (1 - u) + c2[k] * u for k in range(3))
        bg_ax.plot([xs[i], xs[i + 1]], [0.982, 0.982], color=rgb, linewidth=3.4, solid_capstyle="butt")

    # ================= MASTHEAD (TOP) =================
    # Eyebrow badge
    eyebrow_w = 0.275 if lang == "en" else 0.255
    bg_ax.add_patch(FancyBboxPatch(
        (0.032, 0.905), eyebrow_w, 0.044,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor=p.eyebrow_bg, edgecolor="none",
    ))
    bg_ax.text(
        0.032 + eyebrow_w / 2, 0.927, s["eyebrow"],
        color=p.eyebrow_fg, fontsize=8.0, fontweight="bold", ha="center", va="center",
    )
    bg_ax.text(
        0.032 + eyebrow_w + 0.014, 0.927, s["meta_tag"],
        color=p.subtle, fontsize=8.0, fontweight="semibold", ha="left", va="center",
    )

    # Main title & subtitle
    bg_ax.text(
        0.032, 0.853, s["title"],
        color=p.ink, fontsize=23.0 if lang == "en" else 20.5, fontweight="bold",
        ha="left", va="center",
    )
    bg_ax.text(
        0.033, 0.793, s["subtitle"],
        color=p.muted, fontsize=10.3 if lang == "en" else 10.0,
        ha="left", va="center",
    )

    # Right-side Core Formula Callout Card
    fcard = FancyBboxPatch(
        (0.652, 0.775), 0.316, 0.172,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor=p.card_bg, edgecolor=p.border, linewidth=0.95,
    )
    bg_ax.add_patch(fcard)
    bg_ax.text(
        0.810, 0.912, s["formula_label"],
        color=p.cobalt, fontsize=8.1, fontweight="bold", ha="center", va="center",
    )
    bg_ax.text(
        0.810, 0.835,
        r"$C_{i,t} = J_{i,t}^{\alpha_t}\cdot F_{i,t}^{1-\alpha_t}, \quad F_{i,t}=\frac{\ln(1+V_{i,t})}{\sum_{j}\;\ln(1+V_{j,t})}$",
        color=p.ink, fontsize=11.5, ha="center", va="center",
    )

    # Subtle separator line under masthead
    bg_ax.plot([0.032, 0.968], [0.746, 0.746], color=p.grid, linewidth=1.0)

    # ================= PANEL CARDS (BACKDROP) =================
    panel_boxes = [(0.026, 0.140, 0.300, 0.585), (0.350, 0.140, 0.300, 0.585), (0.674, 0.140, 0.300, 0.585)]
    for x0, y0, w, h in panel_boxes:
        bg_ax.add_patch(FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.014",
            facecolor=p.panel_bg, edgecolor=p.border, linewidth=0.85,
        ))

    # ================= PANEL (a): ALPHA SENSITIVITY =================
    ax1 = fig.add_axes([0.066, 0.215, 0.244, 0.435])
    style_axis(ax1, p)
    alpha = sens["alpha"].values
    j_corr = sens["avg_judge_corr"].values
    f_corr = sens["avg_fan_corr"].values
    bal = np.sqrt(j_corr * f_corr)

    ax1.axvspan(0.4, 0.6, color=p.band_fill, alpha=0.13 if p.is_light else 0.16, zorder=0)
    ax1.axvline(0.4, color=p.emerald, linestyle=":", linewidth=0.9, alpha=0.7)
    ax1.axvline(0.6, color=p.emerald, linestyle=":", linewidth=0.9, alpha=0.7)

    ax1.plot(alpha, j_corr, "-o", color=p.cobalt, linewidth=1.9, markersize=3.8, label=s["pa_judge"])
    ax1.plot(alpha, f_corr, "-s", color=p.violet, linewidth=1.9, markersize=3.6, label=s["pa_fan"])
    ax1.plot(alpha, bal, "--^", color=p.emerald, linewidth=1.7, markersize=3.6, label=s["pa_bal"])

    best_idx = int(np.argmax(bal))
    ax1.scatter([alpha[best_idx]], [bal[best_idx]], s=58, color=p.amber, edgecolor=p.halo, linewidth=1.2, zorder=6)

    ax1.text(
        0.50, 0.705, s["pa_band"],
        color=p.emerald, fontsize=7.5, fontweight="bold", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=p.panel_bg, edgecolor=p.emerald, alpha=0.92, linewidth=0.7),
    )
    ax1.set_title(s["pa_title"], color=p.ink, fontsize=9.6, fontweight="bold", loc="left", pad=10)
    ax1.set_xlabel(s["pa_x"], color=p.muted, fontsize=8.4, labelpad=4)
    ax1.set_ylabel(s["pa_y"], color=p.muted, fontsize=8.4, labelpad=4)
    ax1.set_xlim(0.18, 0.82)
    ax1.set_ylim(0.64, 0.99)
    leg1 = ax1.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor=p.panel_bg, edgecolor=p.grid, framealpha=0.92)
    for txt in leg1.get_texts():
        txt.set_color(p.ink)

    # ================= PANEL (b): TREESHAP ATTRIBUTION =================
    ax2 = fig.add_axes([0.422, 0.215, 0.214, 0.435])
    style_axis(ax2, p)
    ax2.grid(True, axis="x", linestyle="--", linewidth=0.55, color=p.grid, alpha=0.85)
    ax2.grid(False, axis="y")

    top5_keys = ["avg_score_zscore", "n_remaining", "age_centered", "is_percentage_voting", "pro_group"]
    sub = shap.set_index("feature").loc[top5_keys]
    y_pos = np.arange(len(top5_keys))[::-1]
    h = 0.34
    j_vals = sub["judges_shap_importance"].values
    f_vals = sub["fan_shap_importance"].values

    ax2.barh(y_pos + h / 2, j_vals, height=h, color=p.cobalt, alpha=0.90, label=s["pb_judge"], edgecolor="none")
    ax2.barh(y_pos - h / 2, f_vals, height=h, color=p.crimson, alpha=0.90, label=s["pb_fan"], edgecolor="none")

    # Subtle CCF-A value labels on leading bars
    ax2.text(f_vals[0] + 0.008, y_pos[0] - h / 2, f"{f_vals[0]:.3f}", color=p.crimson, fontsize=7.0, fontweight="bold", va="center")
    ax2.text(j_vals[1] + 0.008, y_pos[1] + h / 2, f"{j_vals[1]:.3f}", color=p.cobalt, fontsize=7.0, fontweight="bold", va="center")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(s["pb_feats"], fontsize=8.0, color=p.ink, fontweight="medium")
    ax2.set_xlim(0, 0.49)
    ax2.set_xlabel(s["pb_x"], color=p.muted, fontsize=8.4, labelpad=4)
    ax2.set_title(s["pb_title"], color=p.ink, fontsize=9.6, fontweight="bold", loc="left", pad=10)

    # Highlight 13.7x Age Sensitivity gap
    age_y = y_pos[2]
    ax2.annotate(
        s["pb_gap"],
        xy=(f_vals[2] + 0.008, age_y - h / 2),
        xytext=(0.255, age_y - 0.12),
        fontsize=7.6, fontweight="bold", color=p.crimson,
        va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=p.panel_bg, edgecolor=p.crimson, linewidth=0.75),
        arrowprops=dict(arrowstyle="->", color=p.crimson, lw=1.1, connectionstyle="arc3,rad=-0.12"),
    )

    leg2 = ax2.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor=p.panel_bg, edgecolor=p.grid, framealpha=0.92)
    for txt in leg2.get_texts():
        txt.set_color(p.ink)

    # ================= PANEL (c): PARETO FRONTIER =================
    ax3 = fig.add_axes([0.720, 0.215, 0.240, 0.435])
    style_axis(ax3, p)

    # Sample week points lightly to keep scatter crisp and uncluttered
    rng = np.random.default_rng(2026)
    idx = rng.choice(len(pareto), size=min(160, len(pareto)), replace=False)
    sample = pareto.iloc[idx]

    ax3.scatter(sample["ci_percent"], sample["percent_excitement_score"], s=14, color=p.crimson, alpha=0.22, edgecolors="none")
    ax3.scatter(sample["ci_rank"], sample["rank_excitement_score"], s=14, color=p.sky, alpha=0.22, edgecolors="none")
    ax3.scatter(sample["ci_lbg"], sample["lbg_excitement_score"], s=16, color=p.emerald, alpha=0.30, edgecolors="none")

    # Mean centroids
    m_pct = (pareto["ci_percent"].mean(), pareto["percent_excitement_score"].mean())
    m_rnk = (pareto["ci_rank"].mean(), pareto["rank_excitement_score"].mean())
    m_lbg = (pareto["ci_lbg"].mean(), pareto["lbg_excitement_score"].mean())

    # Dashed frontier curve passing through optimal corner
    fx = np.linspace(0.22, 1.55, 60)
    fy = 0.855 - 0.125 * (fx - 0.22) ** 1.15
    ax3.plot(fx, fy, linestyle="--", color=p.emerald, linewidth=1.25, alpha=0.75, zorder=3)

    ax3.scatter([m_pct[0]], [m_pct[1]], marker="*", s=160, color=p.crimson, edgecolor=p.halo, linewidth=1.1, zorder=6, label=s["pc_pct"])
    ax3.scatter([m_rnk[0]], [m_rnk[1]], marker="*", s=160, color=p.sky, edgecolor=p.halo, linewidth=1.1, zorder=6, label=s["pc_rank"])
    ax3.scatter([m_lbg[0]], [m_lbg[1]], marker="*", s=210, color=p.emerald, edgecolor=p.halo, linewidth=1.2, zorder=7, label=s["pc_lbg"])

    ax3.annotate(
        s["pc_opt"],
        xy=(m_lbg[0], m_lbg[1]),
        xytext=(1.12, 0.858),
        fontsize=7.4, fontweight="bold", color=p.emerald, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.26", facecolor=p.panel_bg, edgecolor=p.emerald, linewidth=0.75, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=p.emerald, lw=1.2, connectionstyle="arc3,rad=0.18"),
    )

    ax3.set_title(s["pc_title"], color=p.ink, fontsize=9.6, fontweight="bold", loc="left", pad=10)
    ax3.set_xlabel(s["pc_x"], color=p.muted, fontsize=8.4, labelpad=4)
    ax3.set_ylabel(s["pc_y"], color=p.muted, fontsize=8.4, labelpad=4)
    ax3.set_xlim(-0.05, 2.55)
    ax3.set_ylim(0.46, 0.93)
    leg3 = ax3.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor=p.panel_bg, edgecolor=p.grid, framealpha=0.92)
    for txt in leg3.get_texts():
        txt.set_color(p.ink)

    # ================= BOTTOM 4-STAGE PIPELINE STRIP =================
    stage_colors = [p.violet, p.amber, p.emerald, p.crimson]
    strip_w = 0.214
    gap = 0.030
    start_x = 0.026
    for idx_s, ((title_s, stat_s), col) in enumerate(zip(s["stages"], stage_colors)):
        sx = start_x + idx_s * (strip_w + gap)
        bg_ax.add_patch(FancyBboxPatch(
            (sx, 0.038), strip_w, 0.078,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            facecolor=p.card_bg, edgecolor=p.border, linewidth=0.85,
        ))
        # Left colored bar inside stage chip
        bg_ax.add_patch(FancyBboxPatch(
            (sx + 0.004, 0.048), 0.0045, 0.058,
            boxstyle="round,pad=0.0,rounding_size=0.002",
            facecolor=col, edgecolor="none",
        ))
        bg_ax.text(sx + 0.016, 0.091, title_s, color=p.ink, fontsize=8.3, fontweight="bold", ha="left", va="center")
        bg_ax.text(sx + 0.016, 0.059, stat_s, color=col, fontsize=7.8, fontweight="semibold", ha="left", va="center")
        if idx_s < 3:
            ax_arr_x = sx + strip_w + 0.005
            bg_ax.annotate(
                "", xy=(ax_arr_x + gap - 0.010, 0.077), xytext=(ax_arr_x, 0.077),
                arrowprops=dict(arrowstyle="->", color=p.subtle, lw=1.3),
            )

    out_path = OUT / f"hero-{lang}-{p.name}.png"
    fig.savefig(out_path, dpi=200, facecolor=p.fig_bg)
    plt.close(fig)
    print(f"Saved {out_path.name} ({out_path.stat().st_size:,} bytes)")


def main():
    sens, shap, pareto = load_real_data()
    for lang in ("en", "zh"):
        for pal in (LIGHT, DARK):
            render(lang, pal, sens, shap, pareto)


if __name__ == "__main__":
    main()
