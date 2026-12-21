<a id="top"></a>

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/banner-en-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/banner-en-light.svg" />
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/banner-en-dark.svg" alt="Votes Unseen — 2026 MCM Problem C" width="960" />
</picture>

<br /><br />

<p>
  <strong>Votes Unseen: Inferring Hidden Fan Votes and Redesigning &ldquo;Fairness&rdquo;</strong><br />
  <sub>Complete mathematical modeling, reproducible code, and full paper for <strong>2026 MCM Problem C</strong> (<em>Dancing with the Stars</em> · 34 Seasons).</sub>
</p>

<p>
  <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/stargazers"><img src="https://img.shields.io/github/stars/orbit-nomad/2026_MCM_Problem_C?style=flat-square&logo=github&color=4F46E5&labelColor=0F172A" alt="GitHub Stars" /></a>
  <img src="https://img.shields.io/badge/Competition-2026%20MCM%20Problem%20C-6D28D9?style=flat-square&labelColor=0F172A" alt="2026 MCM Problem C" />
  <img src="https://img.shields.io/badge/Team-%232612205-0284C7?style=flat-square&labelColor=0F172A" alt="Team 2612205" />
  <img src="https://img.shields.io/badge/Scope-34%20Seasons%20%C2%B7%20280%2B%20Weeks-059669?style=flat-square&labelColor=0F172A" alt="34 Seasons" />
  <a href="./2612205.pdf"><img src="https://img.shields.io/badge/Paper-PDF%20Available-E11D48?style=flat-square&logo=adobeacrobatreader&logoColor=white&labelColor=0F172A" alt="Full Paper PDF" /></a>
  <img src="https://img.shields.io/badge/Stack-Python%20%C2%B7%20XGBoost%20%C2%B7%20LaTeX-D97706?style=flat-square&labelColor=0F172A" alt="Python XGBoost LaTeX" />
</p>

<p>
  <strong>English</strong> &nbsp;&middot;&nbsp; <a href="./README.zh-CN.md">简体中文</a>
</p>

<p>
  <a href="#overview">Overview</a> &bull;
  <a href="#framework">Framework</a> &bull;
  <a href="#key-results">Key Results</a> &bull;
  <a href="#methodology">Methodology</a> &bull;
  <a href="#visual-tour">Visual Tour</a> &bull;
  <a href="#reproduce">Reproduce</a> &bull;
  <a href="#structure">Structure</a> &bull;
  <a href="./2612205.pdf">Full Paper</a>
</p>

</div>

<br />

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="overview"></a>

## Overview

In *Dancing with the Stars* (DWTS), weekly eliminations combine expert judges' scores with millions of fan votes — yet true fan voting data has never been publicly disclosed. Across 34 seasons, switching between **Ranking** and **Percentage** aggregation sparked high-profile controversies where contestants with persistently low technical scores advanced deep into the show purely on popularity.

This repository delivers an end-to-end, fully reproducible mathematical modeling pipeline that treats unseen fan votes as **constrained latent variables**, audits historical voting rules via **counterfactual replay**, disentangles judge vs. fan drivers with **SHAP-XGBoost**, and introduces a Pareto-optimal voting mechanism called **LBG-Runoff** (Log-Blended Geometric Runoff).

<table>
  <tr>
    <td width="25%" align="center">
      <h3>87.2% / 76.8%</h3>
      <sub><strong>Elimination CV Accuracy</strong><br />Percentage / Ranking regimes<br />(95% CI avg &plusmn;8.3%)</sub>
    </td>
    <td width="25%" align="center">
      <h3>26.7%</h3>
      <sub><strong>Rule Divergence Rate</strong><br />Weekly outcomes differ across rules<br />(19.1% altered by Judges' Save)</sub>
    </td>
    <td width="25%" align="center">
      <h3>13.7&times;</h3>
      <sub><strong>Fan Age Sensitivity Gap</strong><br />SHAP 0.165 vs 0.012<br />(Judge R&sup2; 0.951 vs Fan 0.309)</sub>
    </td>
    <td width="25%" align="center">
      <h3>&minus;14.8% CI &middot; +18.5%</h3>
      <sub><strong>LBG-Runoff Pareto Gain</strong><br />Controversy drop &amp; Excitement lift<br />(ERP 8.7% &rarr; 5.3%)</sub>
    </td>
  </tr>
</table>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="framework"></a>

## Modeling Framework

<div align="center">
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/framework.png" alt="Votes Unseen — 2026 MCM Problem C LaTeX Modeling & Voting Redesign Framework" width="100%" />
  <br />
  <sub>
    Typeset natively in LaTeX / TikZ with custom duotone icons &amp; embedded mathematical micro-widgets &middot;
    <a href="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/framework.pdf">Vector PDF</a> &bull;
    <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/blob/assets/assets/framework.tex">TikZ Source</a>
  </sub>
</div>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="key-results"></a>

## Key Results &amp; Voting Rule Comparison

Historical backtesting across **34 seasons (280 valid elimination weeks)** confirms that **LBG-Runoff** dominates both legacy DWTS rules on fairness and viewer excitement simultaneously:

| Voting Rule | Controversy Index (CI &darr;) | Extreme Result Prob. (ERP &darr;) | Excitement Score (&uarr;) | Bobby Bones (S27) | Bristol Palin (S11) | Jerry Rice (S2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Percentage Method** *(S3–S27)* | `1.42 ± 0.31` | `8.7%` | `0.453` | Champion *(1st)* | 3rd Place | Runner-up *(2nd)* |
| **Ranking Method** *(S1–2, S28–34)* | `1.38 ± 0.28` | `7.9%` | `0.473` | — | — | — |
| **LBG-Runoff (Ours)** | **`1.21 ± 0.24`** *(−14.8%)* | **`5.3%`** *(−39.1% rel.)* | **`0.537`** *(+18.5%)* | **6th Place** | **5th Place** | **4th Place** |

> [!TIP]
> **Actionable Producer Guidance**: Setting dynamic weight $\alpha_t$ from `0.6` (early technical weeks) down to `0.4` (late fan-driven weeks) keeps the judge–fan balance score $B(\alpha) = \sqrt{\rho_J \rho_F}$ above `0.82` across the robust band $\alpha \in [0.4, 0.6]$, while cutting high-controversy weeks ($\text{CI} > 2$) by **45%** and extending weekly suspense from 8 to 14 minutes.

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="methodology"></a>

## Four-Task Methodology

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>Task 1 &middot; BFE-Prior Latent Fan-Vote Inference</h4>
      <ul>
        <li><strong>Log-Space Geometric Prior</strong>: Combines judge performance softmax $s_i^{(w)}$, Google Trends shift $\Delta p_i$, instant broadcast trend $t_i^{(w)}$, and regional index $d_i$, calibrated with viewership power law $T = 0.1043\,V^{3.282}$.</li>
        <li><strong>Constrained Inverse Optimization</strong>: Solves weekly probability simplex &amp; elimination inequalities with slack $\varepsilon_w$ across 6 solvers (<code>PercentSmooth</code> avg hit rate <strong>0.839</strong>; CV <strong>87.2%</strong> / <strong>76.8%</strong>).</li>
        <li><strong>Uncertainty Quantification</strong>: Bootstrap &amp; Monte Carlo bounds prove certainty varies across both contestants and competition weeks (avg 95% CI <strong>&plusmn;8.3%</strong>).</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h4>Task 2 &middot; Counterfactual Rule Replay &amp; Bias Audit</h4>
      <ul>
        <li><strong>All-Season Replay</strong>: Re-simulates all 34 seasons under both <strong>Percentage</strong> ($p_J + p_V$) and <strong>Ranking</strong> ($r_J + r_V$) rules, uncovering a <strong>26.7%</strong> weekly disagreement rate.</li>
        <li><strong>Quantified Rule Bias</strong>: Percentage preserves absolute vote gaps and aligns significantly closer with pure fan votes (<strong>73.7%</strong> vs <strong>66.6%</strong>, $p &lt; 0.05$); Ranking compresses disparities toward judges.</li>
        <li><strong>Judges' Save &amp; Monte Carlo Stress Test</strong>: Judges' Save flips <strong>19.1%</strong> of applicable eliminations; 1,000-run noisy simulations audit Jerry Rice, Billy Ray Cyrus, Bristol Palin, and Bobby Bones.</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>Task 3 &middot; Multi-Model Ensemble &amp; TreeSHAP Attribution</h4>
      <ul>
        <li><strong>4-Model Cross-Validation</strong>: OLS, Ridge, Random Forest, and 5-fold CV XGBoost predict judge scores accurately ($R^2 = 0.951$ XGB / $0.957$ RF), whereas fan votes carry strong exogenous noise ($R^2 = 0.309$ / $0.407$).</li>
        <li><strong>Divergent Drivers</strong>: Judges remain demographically neutral; fan votes show <strong>13.7&times;</strong> stronger age sensitivity (SHAP <code>0.165</code> vs <code>0.012</code>) favoring younger celebrities.</li>
        <li><strong>Industry &amp; Pro-Dancer Effects</strong>: Comedians gain a fan premium (OR <code>1.218</code>) while models face a penalty (OR <code>0.607</code>); pro-dancer judge vs. fan effects correlate only weakly ($r = 0.47,\, p = 0.008$).</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h4>Task 4 &middot; LBG-Runoff System &amp; Sensitivity</h4>
      <ul>
        <li><strong>Log-Blended Geometric Score</strong>: Logarithmic compression $\ln(1+V_{i,t})$ dampens 5:1 vote brigading to <code>1.11:1</code>; geometric blending $J_{i,t}^{\alpha_t} \cdot F_{i,t}^{1-\alpha_t}$ penalizes single-axis skew.</li>
        <li><strong>Two-Stage Danger Zone + Runoff</strong>: Bottom $k=3$ enter the Danger Zone; Runoff resolves elimination via $R_i = 0.6\,p_J^{(i)} + 0.4\,p_V^{(i)}$, creating a natural redemption climax.</li>
        <li><strong>Pareto Frontier &amp; Producer Memo</strong>: Achieves Pareto optimality in Fairness–Excitement space with a full executive memorandum to DWTS producers.</li>
      </ul>
    </td>
  </tr>
</table>

<details>
<summary><strong>📐 Core Mathematical Formulations (BFE-Prior &amp; LBG-Runoff)</strong></summary>

#### 1. Log-Space Geometric Prior (Model A: BFE-Prior)

$$\log \hat{f}_i^{(w)} = \frac{1}{\sum_k \alpha_k}\Big(\alpha_1 \log s_i^{(w)} + \alpha_2 \log \Delta p_i + \alpha_3 \log t_i^{(w)} + \alpha_4 \log d_i\Big) + C$$

#### 2. Log-Blended Geometric Score &amp; Two-Stage Runoff (Task 4)

$$C_{i,t} = \left(J_{i,t}\right)^{\alpha_t} \times \left(F_{i,t}\right)^{1-\alpha_t}, \qquad J_{i,t} = \frac{S_{i,t}}{\sum_j S_{j,t}}, \qquad F_{i,t} = \frac{\ln(1 + V_{i,t})}{\sum_j \ln(1 + V_{j,t})}$$

$$\alpha_t = 0.6 - 0.2 \cdot \frac{t}{T}, \qquad R_i = 0.6\,\frac{S_i}{\sum_j S_j} + 0.4\,\frac{V_i}{\sum_j V_j} \quad (i \in \text{Danger Zone},\; k=3)$$

</details>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="visual-tour"></a>

## Visual Tour

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task2_alignment.png" alt="Voting-Rule Alignment Comparison" width="100%" /><br />
      <strong>Task 2 &middot; Voting-Rule Alignment</strong><br />
      <sub>Season-by-season agreement of Percentage vs. Ranking rules with pure fan voting and pure judge scoring across 34 seasons.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task3_shap_importance.png" alt="TreeSHAP Feature Attribution" width="100%" /><br />
      <strong>Task 3 &middot; TreeSHAP Feature Attribution</strong><br />
      <sub>Global mean <code>|SHAP|</code> decomposition exposing the 13.7&times; age sensitivity divergence between judge scores and fan votes.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task4_lbg_formula.png" alt="LBG Formula Balancing Skill and Popularity" width="100%" /><br />
      <strong>Task 4 &middot; LBG Log-Compression &amp; Geometric Blend</strong><br />
      <sub>Demonstrates how $\ln(1+V)$ compression prevents extreme fan vote shares from overwhelming technical judge scores.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task4_pareto_scatter.png" alt="Fairness vs Excitement Pareto Frontier" width="100%" /><br />
      <strong>Task 4 &middot; Fairness&ndash;Excitement Pareto Frontier</strong><br />
      <sub>LBG-Runoff (green) dominates both legacy rules by simultaneously reducing controversy and lifting weekly excitement.</sub>
    </td>
  </tr>
</table>

<details>
<summary><strong>📊 Additional Figures: Alpha Sensitivity, SHAP Pipeline &amp; Task 1 Consistency</strong></summary>
<br />
<p align="center">
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/sensitivity_alpha.png" alt="Alpha Weight Sensitivity Analysis" width="90%" /><br />
  <sub><strong>Sensitivity Analysis</strong> — Judge vs. fan correlation trade-off and Balance Score optimization confirming robustness across $\alpha \in [0.4, 0.6]$.</sub>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task3_shap_framework.png" alt="SHAP-XGBoost Interpretation Pipeline" width="90%" /><br />
  <sub><strong>SHAP-XGBoost Pipeline</strong> — Dual-branch judge vs. fan interpretation workflow cross-checked against OLS, Ridge, and Random Forest.</sub>
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task1_consistency.png" alt="Task 1 Model Consistency Metrics" width="85%" /><br />
  <sub><strong>Task 1 Consistency</strong> — Elimination hit rate, Bottom-2 match rate, and Kendall's $\tau$ across the six inverse-optimization solvers.</sub>
</p>
</details>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="reproduce"></a>

## Reproduce the Full Pipeline

### 1. Environment Setup
```bash
git clone https://github.com/orbit-nomad/2026_MCM_Problem_C.git
cd 2026_MCM_Problem_C
pip install -r requirements.txt
```

### 2. Run Modeling Scripts (Tasks 1–4 &amp; Sensitivity)
```bash
python 2026_MCM_C/src/date_preprocess.py
python 2026_MCM_C/src/task1.py --emit-fan-share-final --estimate-total-votes --emit-fan-votes
python 2026_MCM_C/src/task2.py
python 2026_MCM_C/src/task3.py
python 2026_MCM_C/src/task4.py
python 2026_MCM_C/src/sensitivity.py
```

<details>
<summary><strong>Regenerate Figures &amp; Compile the LaTeX Paper (<code>2612205.pdf</code>)</strong></summary>

```bash
# Regenerate publication figures under 2026_MCM_C/figs/
python scripts/task_1_visualization.py
python scripts/task_2_visualization.py
python scripts/task_3_visualization.py
python scripts/task_4_visualization.py

# Compile the full MCM paper (keep 2026_MCM_C/figs/ directory intact)
xelatex report-en.tex
xelatex report-en.tex
```

</details>

<a id="structure"></a>

<details>
<summary><strong>📂 Repository Structure &amp; Quick Entry Points</strong></summary>

```text
2026_MCM_Problem_C/
├── README.md / README.zh-CN.md        # Bilingual documentation (English default)
├── 2612205.pdf                        # Final compiled MCM 2026 paper (Team #2612205)
├── report-en.tex / mcmthesis.cls      # Full LaTeX paper source & MCM thesis template
├── requirements.txt                   # Python dependencies
├── scripts/                           # Visualization regeneration scripts (Tasks 1–4)
├── 2026_MCM_C/
│   ├── src/                           # Core modeling code (preprocess, task1–4, sensitivity)
│   ├── data/raw/                      # Raw DWTS scores, Bottom-2 logs & viewership CSVs
│   ├── data/processed/                # Estimated fan shares, Monte Carlo & SHAP outputs
│   ├── figs/                          # All paper figures referenced by report-en.tex
│   ├── Task1.md .. Task4.md           # Detailed task notes & Task2_Report.md
│   └── problem_zh.md                  # Chinese problem statement notes
└── 额外数据集/                         # Supplemental Google Trends, premiere dates & region data
```

- **[`2612205.pdf`](./2612205.pdf)** — Complete final paper (*Votes Unseen*)
- **[`report-en.tex`](./report-en.tex)** — LaTeX source of the final paper
- **[`2026_MCM_C/Task2_Report.md`](./2026_MCM_C/Task2_Report.md)** — Detailed voting-rule comparison &amp; case-study report
- **[`2026_MCM_C/data/processed/`](./2026_MCM_C/data/processed/)** — All exported model outputs and summary tables
- **[`assets` branch](https://github.com/orbit-nomad/2026_MCM_Problem_C/tree/assets/assets)** — Dedicated branch hosting `framework.tex` / `framework.pdf` / `framework.png`, custom icons, adaptive SVG banners, and curated README figures

</details>

<details>
<summary><strong>📖 Citation (BibTeX)</strong></summary>

```bibtex
@misc{orbitnomad2026mcm_c,
  title  = {Votes Unseen: Inferring Hidden Fan Votes and Redesigning ``Fairness''},
  author = {MCM Team 2612205 (orbit-nomad)},
  year   = {2026},
  note   = {2026 Mathematical Contest in Modeling (MCM), Problem C},
  url    = {https://github.com/orbit-nomad/2026_MCM_Problem_C}
}
```

</details>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<div align="center">
  <p>
    <sub>
      <strong>2026 MCM Problem C</strong> &middot; Team <code>#2612205</code> &middot;
      <a href="./2612205.pdf">Read Full Paper (PDF)</a> &middot;
      <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/tree/assets/assets">Browse Visual Assets</a> &middot;
      <a href="#top">Back to Top &uarr;</a>
    </sub>
  </p>
</div>
