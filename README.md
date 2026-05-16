# 2026 MCM Problem C

This repository contains the final paper and reproducible code for 2026 MCM Problem C.

## Contents

- `2612205.pdf`: final submitted paper.
- `report-en.tex` and `mcmthesis.cls`: LaTeX source and class file for the paper.
- `2026_MCM_C/src/`: modeling scripts for data preprocessing and Tasks 1-4.
- `2026_MCM_C/data/raw/`: raw input data used by the models.
- `2026_MCM_C/data/processed/`: processed data and model outputs used in the paper.
- `2026_MCM_C/figs/`: figures referenced by the paper.
- `2026_MCM_C/*.md`: task notes, problem notes, and data-processing documentation.
- `额外数据集/`: supplemental datasets used by Task 1 defaults.
- `scripts/`: helper scripts for regenerating visualizations.

## Python Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

`shap` is optional. Task 3 will still run without it, but SHAP-based interpretation figures require it.

## Reproduction Order

From the repository root:

```bash
python 2026_MCM_C/src/date_preprocess.py
python 2026_MCM_C/src/task1.py --emit-fan-share-final --estimate-total-votes --emit-fan-votes
python 2026_MCM_C/src/task2.py
python 2026_MCM_C/src/task3.py
python 2026_MCM_C/src/task4.py
python 2026_MCM_C/src/sensitivity.py
```

Some visualization-only scripts are in `scripts/` and can be run after the model outputs exist.

## Paper Build

The paper source references figures under `2026_MCM_C/figs/`, so keep the directory layout unchanged when compiling:

```bash
xelatex report-en.tex
xelatex report-en.tex
```

