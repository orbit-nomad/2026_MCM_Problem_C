<a id="top"></a>

<div align="center">

<h1>Votes Unseen</h1>

<p>
  <strong>Inferring Hidden Fan Votes and Redesigning &ldquo;Fairness&rdquo; for <em>Dancing with the Stars</em></strong><br />
  <sub>2026 Mathematical Contest in Modeling (MCM) &middot; Problem C &middot; Team <code>#2612205</code> &middot; 34 Seasons &middot; 280+ Elimination Weeks</sub>
</p>

<p>
  <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/stargazers"><img src="https://img.shields.io/github/stars/orbit-nomad/2026_MCM_Problem_C?style=flat-square&logo=github&color=2563EB&labelColor=0F172A" alt="GitHub Stars" /></a>
  <a href="./2612205.pdf"><img src="https://img.shields.io/badge/Paper-Full%20PDF-E11D48?style=flat-square&logo=adobeacrobatreader&logoColor=white&labelColor=0F172A" alt="Full Paper PDF" /></a>
  <a href="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/framework.pdf"><img src="https://img.shields.io/badge/Framework-LaTeX%20Vector%20PDF-7C3AED?style=flat-square&logo=latex&logoColor=white&labelColor=0F172A" alt="LaTeX Framework PDF" /></a>
  <img src="https://img.shields.io/badge/Competition-2026%20MCM%20Problem%20C-0284C7?style=flat-square&labelColor=0F172A" alt="2026 MCM Problem C" />
  <img src="https://img.shields.io/badge/Result-Pareto%20Optimal%20LBG--Runoff-059669?style=flat-square&labelColor=0F172A" alt="Pareto Optimal" />
  <img src="https://img.shields.io/badge/Stack-Python%20%C2%B7%20XGBoost%20%C2%B7%20SHAP%20%C2%B7%20TikZ-D97706?style=flat-square&labelColor=0F172A" alt="Python XGBoost SHAP TikZ" />
</p>

<p>
  <strong>English</strong> &nbsp;&middot;&nbsp; <a href="./README.zh-CN.md">简体中文</a>
</p>

<p>
  <a href="#tldr">TL;DR</a> &bull;
  <a href="#framework">LaTeX Framework</a> &bull;
  <a href="#benchmarks">Benchmarks</a> &bull;
  <a href="#methodology">Methodology</a> &bull;
  <a href="#visual-tour">Visual Tour</a> &bull;
  <a href="#reproduce">Reproduce</a> &bull;
  <a href="#structure">Repository</a> &bull;
  <a href="#citation">BibTeX</a>
</p>

<br />

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/hero-en-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/hero-en-light.png" />
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/hero-en-light.png" alt="Votes Unseen — CCF-A Style Multi-Panel Research Teaser (34 Seasons of DWTS)" width="100%" />
</picture>

<br />
<sub>
  <em>Data-driven CCF-A publication teaser rendered directly from processed 34-season CSVs in Python (<a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/blob/assets/assets/generate_hero_ccfa.py">generate_hero_ccfa.py</a>) &middot; Automatically adapts to GitHub Light &amp; Dark mode.</em>
</sub>

</div>

<details>
<summary><strong>🌗 Preview Light &amp; Dark Hero Teaser Side-by-Side</strong></summary>
<br />
<table>
  <tr>
    <th width="50%">☀️ Light Mode · Editorial White</th>
    <th width="50%">🌙 Dark Mode · Midnight Slate</th>
  </tr>
  <tr>
    <td><img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/hero-en-light.png" alt="Hero Teaser Light Mode" width="100%" /></td>
    <td><img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/hero-en-dark.png" alt="Hero Teaser Dark Mode" width="100%" /></td>
  </tr>
</table>
</details>

<br />

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="tldr"></a>

## TL;DR &amp; Core Contributions

> [!IMPORTANT]
> **Scientific Problem**: Across 34 seasons of *Dancing with the Stars* (DWTS), weekly eliminations blend expert judge scores with millions of **unobserved fan votes**. We formulate hidden fan voting as a **constrained Bayesian inverse-optimization problem**, audit 34 seasons of scoring rules via **counterfactual replay**, disentangle judge vs. audience drivers with **TreeSHAP**, and introduce **LBG-Runoff** — a Pareto-optimal voting rule that cuts controversy by **14.8%** while lifting viewer excitement by **18.5%**.

<table>
  <tr>
    <td width="25%" align="center">
      <h3>87.2% / 76.8%</h3>
      <sub><strong>Elimination CV Accuracy</strong><br />Percentage / Ranking regimes<br />(95% CI avg &plusmn;8.3% &middot; Hit 0.839)</sub>
    </td>
    <td width="25%" align="center">
      <h3>26.7%</h3>
      <sub><strong>Cross-Rule Divergence</strong><br />Weekly eliminations differ<br />(19.1% flipped by Judges' Save)</sub>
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

- **`[C1]` Bayesian Latent Fan-Vote Inversion (`BFE-Prior`)** — Integrates Google Trends shift, broadcast viewership power law ($T = 0.1043\,V^{3.282}$), judge scores, and regional priors in log-space, solved under weekly elimination inequalities with slack variables and bootstrap uncertainty quantification.
- **`[C2]` Counterfactual 34-Season Rule Audit** — Proves statistically that Percentage aggregation favors fan votes significantly more than Ranking (**73.7% vs. 66.6%** fan alignment, $p < 0.05$) and quantifies Judges' Save intervention (**19.1%** of applicable weeks) alongside 1,000-run Monte Carlo risk profiles on four iconic controversies.
- **`[C3]` Dual-System TreeSHAP Disentanglement** — Cross-validates OLS, Ridge, Random Forest, and XGBoost to expose the fundamental judge–fan asymmetry: technical scores are highly predictable ($R^2 > 0.87$) and demographically neutral, whereas fan votes exhibit strong age bias (**13.7&times;** SHAP ratio), industry divergence, and weak pro-dancer correlation ($r = 0.47$).
- **`[C4]` Pareto-Optimal `LBG-Runoff` Mechanism &amp; Producer Memo** — Combines logarithmic vote compression ($\ln(1+V)$), dynamic geometric blending ($\alpha_t: 0.6 \to 0.4$), and a two-stage **Danger Zone ($k=3$) + Runoff** climax with zero major broadcast infrastructure overhaul.

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="framework"></a>

## End-to-End Modeling Framework

<div align="center">
  <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/framework.png" alt="Votes Unseen — 2026 MCM Problem C LaTeX Modeling & Voting Redesign Framework" width="100%" />
  <br />
  <sub>
    Natively typeset in <strong>LaTeX / TikZ</strong> with 8 bespoke duotone vector icons &amp; embedded mathematical micro-widgets &middot;
    <a href="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/framework.pdf">Download Vector PDF</a> &bull;
    <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/blob/assets/assets/framework.tex">Inspect TikZ Source</a> &bull;
    <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/blob/assets/assets/generate_icons.py">Icon Generator</a>
  </sub>
</div>

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-light.svg" />
    <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/divider-dark.svg" width="100%" alt="" />
  </picture>
</div>

<a id="benchmarks"></a>

## Quantitative Benchmarks &amp; Historical Backtesting

### Table 1 &middot; Voting System Fairness, Excitement &amp; Controversial Case Replay (34 Seasons, 280 Weeks)

| Voting Rule | Controversy Index (CI &darr;) | Extreme Result Prob. (ERP &darr;) | Excitement Score (&uarr;) | Bobby Bones (S27) | Bristol Palin (S11) | Jerry Rice (S2) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Percentage Method** *(S3–S27)* | `1.42 ± 0.31` | `8.7%` | `0.453` | Champion *(1st)* | 3rd Place | Runner-up *(2nd)* |
| **Ranking Method** *(S1–2, S28–34)* | `1.38 ± 0.28` | `7.9%` | `0.473` | — | — | — |
| **LBG-Runoff (Ours)** | **`1.21 ± 0.24`** *(−14.8%)* | **`5.3%`** *(−39.1% rel.)* | **`0.537`** *(+18.5%)* | **6th Place** | **5th Place** | **4th Place** |

### Table 2 &middot; Predictive Modeling Benchmark (5-Fold Cross-Validation, Task 3)

| Model | Judge Score $R^2$ | Fan Vote $R^2$ | Interpretability | Primary Role |
| :--- | :---: | :---: | :---: | :--- |
| **XGBoost** ($\eta=0.1,\, d=4$) | `0.951 ± 0.023` | `0.309 ± 0.029` | TreeSHAP ($O(TLD^2)$) | Exact marginal feature attribution |
| **Random Forest** | **`0.957 ± 0.012`** | **`0.407 ± 0.096`** | Gini / Permutation | Non-linear stability cross-check |
| **Ridge Regression** | `0.874 ± 0.038` | `0.321 ± 0.088` | Direct $\beta$ &amp; Odds Ratios | Parametric significance &amp; industry OR |

> [!TIP]
> **Executive Producer Deployment Blueprint**: Decay dynamic judge weight $\alpha_t$ from `0.6` (early technical weeks) to `0.4` (late finale weeks) inside the robust safety interval $\alpha \in [0.4, 0.6]$ ($B(\alpha) > 0.82$). Monte Carlo simulations project a **45% reduction** in high-controversy weeks ($\text{CI} > 2$, `12.3% → 6.7%`) and an extension of weekly live suspense from **8 to 14 minutes**.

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
        <li><strong>Log-Space Geometric Prior</strong>: Integrates judge softmax $s_i^{(w)}$, Google Trends shift $\Delta p_i$, instant broadcast trend $t_i^{(w)}$, and regional factor $d_i$ with total-vote power law $T = 0.1043\,V^{3.282}$.</li>
        <li><strong>Constrained QP / MILP Inversion</strong>: Solves weekly simplex &amp; elimination constraints with slack $\varepsilon_w$ across 6 solvers (<code>PercentSmooth</code> avg hit rate <strong>0.839</strong>; CV <strong>87.2%</strong> / <strong>76.8%</strong>).</li>
        <li><strong>Uncertainty Diagnostics</strong>: Bootstrap &amp; Monte Carlo bounds demonstrate heterogeneous identifiability across contestants and weeks (avg 95% CI <strong>&plusmn;8.3%</strong>).</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h4>Task 2 &middot; Counterfactual Rule Replay &amp; Bias Audit</h4>
      <ul>
        <li><strong>34-Season Replay</strong>: Applies both <strong>Percentage</strong> ($p_J + p_V$) and <strong>Ranking</strong> ($r_J + r_V$) rules across every season, exposing a <strong>26.7%</strong> weekly disagreement rate.</li>
        <li><strong>Quantified Rule Bias</strong>: Percentage preserves raw vote differentials and aligns closer with fan votes (<strong>73.7% vs. 66.6%</strong>, $p &lt; 0.05$); Ranking compresses vote surges into ordinal steps.</li>
        <li><strong>Judges' Save &amp; Stress Tests</strong>: Judges' Save changes <strong>19.1%</strong> of eligible eliminations; 1,000-run Monte Carlo simulations ($\pm 5\%$ noise) audit Jerry Rice, Billy Ray Cyrus, Bristol Palin, and Bobby Bones.</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>Task 3 &middot; Multi-Model Ensemble &amp; TreeSHAP Attribution</h4>
      <ul>
        <li><strong>Predictability Asymmetry</strong>: Observable performance drives judge scores ($R^2 = 0.951$–$0.957$), whereas fan voting reflects noisy exogenous popularity ($R^2 = 0.309$–$0.407$).</li>
        <li><strong>Divergent Drivers</strong>: Judges remain demographically neutral; fans exhibit <strong>13.7&times;</strong> stronger age sensitivity (SHAP <code>0.165</code> vs <code>0.012</code>) favoring younger stars.</li>
        <li><strong>Industry &amp; Partner Effects</strong>: Comedians enjoy a fan premium (OR <code>1.218</code>) while models face a penalty (OR <code>0.607</code>); pro-dancer judge–fan correlation is weak ($r = 0.47,\, p = 0.008$).</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h4>Task 4 &middot; LBG-Runoff System &amp; Sensitivity</h4>
      <ul>
        <li><strong>Log-Blended Geometric Score</strong>: $\ln(1+V_{i,t})$ compresses 5:1 vote brigading to <code>1.11:1</code>; geometric blending $J_{i,t}^{\alpha_t} \cdot F_{i,t}^{1-\alpha_t}$ penalizes single-axis skew.</li>
        <li><strong>Two-Stage Danger Zone + Runoff</strong>: Bottom $k=3$ enter the Danger Zone; Runoff resolves elimination via $R_i = 0.6\,p_J^{(i)} + 0.4\,p_V^{(i)}$, creating a high-drama redemption arc.</li>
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

#### 3. Composite Excitement Metric

$$\text{Excitement} = \frac{1}{3}\Big(\underbrace{\frac{1}{1+\text{CV}}}_{\text{Comp}} + \underbrace{\frac{1}{1+\Delta_{\text{gap}}}}_{\text{UP}} + \underbrace{\frac{k}{n}\Big(1 - \frac{|C_{(n-k+1)}-C_{(n-k)}|}{C_{(1)}-C_{(n)}}\Big)}_{\text{DI}}\Big)$$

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
      <strong>Task 2 &middot; Voting-Rule Alignment Across 34 Seasons</strong><br />
      <sub>Season-by-season agreement of Percentage vs. Ranking rules with pure fan voting and pure judge scoring.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task3_shap_importance.png" alt="TreeSHAP Feature Attribution" width="100%" /><br />
      <strong>Task 3 &middot; TreeSHAP Feature Attribution</strong><br />
      <sub>Global mean <code>|SHAP|</code> decomposition exposing the 13.7&times; age sensitivity gap between judges and fans.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task4_lbg_formula.png" alt="LBG Formula Balancing Skill and Popularity" width="100%" /><br />
      <strong>Task 4 &middot; LBG Log-Compression &amp; Geometric Blend</strong><br />
      <sub>Shows how $\ln(1+V)$ compression prevents runaway vote disparities from overwhelming technical judge scores.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/figs/task4_pareto_scatter.png" alt="Fairness vs Excitement Pareto Frontier" width="100%" /><br />
      <strong>Task 4 &middot; Fairness&ndash;Excitement Pareto Frontier</strong><br />
      <sub>LBG-Runoff (green) dominates both legacy rules by simultaneously reducing controversy and raising excitement.</sub>
    </td>
  </tr>
</table>

<details>
<summary><strong>📊 Extended Figures: Alpha Sensitivity, SHAP-XGBoost Pipeline &amp; Task 1 Solvers</strong></summary>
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

```bash
# 1. Clone & install Python dependencies
git clone https://github.com/orbit-nomad/2026_MCM_Problem_C.git
cd 2026_MCM_Problem_C
pip install -r requirements.txt

# 2. Execute end-to-end modeling pipeline (Preprocessing → Tasks 1–4 → Sensitivity)
python 2026_MCM_C/src/date_preprocess.py
python 2026_MCM_C/src/task1.py --emit-fan-share-final --estimate-total-votes --emit-fan-votes
python 2026_MCM_C/src/task2.py
python 2026_MCM_C/src/task3.py
python 2026_MCM_C/src/task4.py
python 2026_MCM_C/src/sensitivity.py
```

<details>
<summary><strong>🎨 Regenerate Figures &amp; Compile the LaTeX Paper (<code>2612205.pdf</code>)</strong></summary>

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
<summary><strong>📂 Repository Layout &amp; Quick Entry Points</strong></summary>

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

| Entry Point | Description |
| :--- | :--- |
| **[`2612205.pdf`](./2612205.pdf)** | Complete final submitted paper (*Votes Unseen*) |
| **[`report-en.tex`](./report-en.tex)** | Full LaTeX paper source |
| **[`2026_MCM_C/Task2_Report.md`](./2026_MCM_C/Task2_Report.md)** | Detailed voting-rule comparison &amp; case-study report |
| **[`2026_MCM_C/data/processed/`](./2026_MCM_C/data/processed/)** | All exported CSV results, bootstrap bounds &amp; SHAP tables |
| **[`assets` branch](https://github.com/orbit-nomad/2026_MCM_Problem_C/tree/assets/assets)** | Dedicated branch hosting Python CCF-A Hero Teasers, LaTeX `framework.{tex,pdf,png}`, custom icons &amp; figures |

</details>

<a id="citation"></a>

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
      <a href="./2612205.pdf">Full Paper (PDF)</a> &middot;
      <a href="https://raw.githubusercontent.com/orbit-nomad/2026_MCM_Problem_C/assets/assets/framework.pdf">Framework (PDF)</a> &middot;
      <a href="https://github.com/orbit-nomad/2026_MCM_Problem_C/tree/assets/assets">Assets Branch</a> &middot;
      <a href="#top">Back to Top &uarr;</a>
    </sub>
  </p>
</div>
