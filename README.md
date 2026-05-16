# 2026 MCM Problem C 🪩

This repository contains our full modeling workspace for **2026 MCM Problem C**, centered on the voting system of *Dancing with the Stars* (DWTS).

We estimate hidden fan votes, compare scoring rules, analyze contestant characteristics, and propose a fairer voting framework called **LBG-Runoff**.

![Our work](2026_MCM_C/figs/Our%20Work/Our%20Work.png)

## The Core Question

DWTS combines expert judges' scores with fan votes, but true fan voting data is not public. That creates a nice modeling challenge:

> Can we infer weekly fan preferences from eliminations, test whether voting rules are fair, and design a better rule for future seasons?

## Project Highlights

| Task | What we modeled | Main output |
| --- | --- | --- |
| Task 1 | Hidden weekly fan vote shares | Latent-variable estimation with consistency and uncertainty metrics |
| Task 2 | Rank method vs percentage method | Rule comparison, disagreement analysis, controversial-case simulations |
| Task 3 | Contestant traits and performance | Regression, tree models, SHAP, industry/pro-dancer effect analysis |
| Task 4 | New voting system | LBG-Runoff, fairness/excitement backtesting, sensitivity analysis |

## Key Findings

- 📌 **Fan vote estimation:** the best smooth percentage model reaches an average elimination hit rate of about `0.839`.
- ⚖️ **Voting rule disagreement:** rank and percentage methods disagree in about one quarter of analyzed weeks.
- 🧠 **Trait modeling:** judge scores are highly predictable from features (`R² > 0.87` across several models), while fan votes are much noisier (`R² < 0.41`).
- ✨ **New rule:** LBG-Runoff reduces the Controversy Index by `14.8%`, decreases Extreme Result Probability from `8.7%` to `5.3%`, and increases the excitement metric by `18.5%`.
- 🔧 **Robustness:** the recommended parameter range is approximately `alpha ∈ [0.4, 0.6]`.

## Visual Tour

### Voting-rule alignment

![Task 2 alignment](2026_MCM_C/figs/task2/fig2_alignment_comparison.png)

### Feature and contestant-characteristic analysis

![Task 3 SHAP](2026_MCM_C/figs/task3/SHAP-XGBoost.png)

### Fairness vs excitement

![Fairness excitement scatter](2026_MCM_C/figs/task4/fig12_fairness_excitement_scatter.png)

### Sensitivity analysis

![Alpha sensitivity](2026_MCM_C/figs/sensitivity/fig03_alpha_sensitivity.png)

## Repository Structure

```text
.
├── 2612205.pdf                  # final paper
├── report-en.tex                # LaTeX source
├── requirements.txt             # Python dependencies
├── scripts/                     # visualization regeneration scripts
├── 2026_MCM_C/
│   ├── src/                     # modeling scripts for Tasks 1-4
│   ├── data/raw/                # raw contest and ratings data
│   ├── data/processed/          # model outputs and tables
│   ├── figs/                    # paper figures
│   ├── Task*.md                 # task notes and reports
│   └── problem_zh.md            # Chinese problem statement notes
└── 额外数据集/                   # supplemental datasets
```

## Reproduce The Pipeline

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the modeling scripts from the repository root:

```bash
python 2026_MCM_C/src/date_preprocess.py
python 2026_MCM_C/src/task1.py --emit-fan-share-final --estimate-total-votes --emit-fan-votes
python 2026_MCM_C/src/task2.py
python 2026_MCM_C/src/task3.py
python 2026_MCM_C/src/task4.py
python 2026_MCM_C/src/sensitivity.py
```

Regenerate selected figures:

```bash
python scripts/task_1_visualization.py
python scripts/task_2_visualization.py
python scripts/task_3_visualization.py
python scripts/task_4_visualization.py
```

## Build The Paper

The paper source references figures under `2026_MCM_C/figs/`, so keep the directory layout unchanged.

```bash
xelatex report-en.tex
xelatex report-en.tex
```

## Useful Entry Points

- [`2612205.pdf`](2612205.pdf): final paper
- [`report-en.tex`](report-en.tex): paper source
- [`2026_MCM_C/Task2_Report.md`](2026_MCM_C/Task2_Report.md): voting-rule comparison report
- [`2026_MCM_C/data/processed/`](2026_MCM_C/data/processed/): processed results and model tables
- [`2026_MCM_C/figs/`](2026_MCM_C/figs/): all figures used in the paper

## Takeaway

Our model treats missing fan votes as latent variables and turns a TV-show voting system into a measurable fairness problem. The final LBG-Runoff rule tries to preserve entertainment value while reducing extreme popularity-driven outcomes.
