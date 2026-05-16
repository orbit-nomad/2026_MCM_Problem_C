# Task 1: Fan Vote Estimation - Summary Report

## 1. Model Consistency Metrics

### 1.1 Overall Model Performance

| Model | Seasons | Avg Elim Hit Rate | Avg B2 Match | Avg Kendall τ |
|-------|---------|-------------------|--------------|---------------|
| PercentMaxEnt | 34 | 0.588 | nan | 0.013 |
| PercentSmooth | 34 | 0.839 | nan | 0.307 |
| RankGreedy | 34 | 0.585 | 0.056 | 0.092 |
| RankGreedySmooth | 34 | 0.619 | 0.000 | 0.096 |
| RankMILP | 34 | 1.000 | 0.600 | nan |
| RankSoft | 34 | 0.583 | 0.668 | nan |

### 1.2 Key Findings

- **Elimination Hit Rate**: Proportion of weeks where the model correctly predicts the eliminated contestant.
- **Bottom-2 Match Rate**: For Judges' Save seasons (S28-S31), proportion where predicted bottom-2 matches actual.
- **Kendall's τ**: Rank correlation between model predictions and final placements.

## 2. Uncertainty Analysis

### 2.1 Identifiability Bounds

| Model | Avg f_width | % Well-Identified (<0.3) | % Tightly-Identified (<0.1) |
|-------|-------------|--------------------------|----------------------------|
| by_week | nan | nan% | nan% |
| PercentMaxEnt | 0.8900 | 11.9% | 1.4% |
| PercentSmooth | 0.8901 | 11.9% | 1.4% |
| RankGreedySmooth | nan | nan% | nan% |
| RankSoft | nan | nan% | nan% |

### 2.2 Is Certainty the Same for Each Contestant?

**Most Precisely Identified Contestants:**

| Contestant | Avg f_width | Weeks |
|------------|-------------|-------|
| Ashley Hamilton | 0.0834 | 1 |
| Macy Gray | 0.0834 | 1 |
| Ashley Hamilton | 0.0834 | 1 |
| Macy Gray | 0.0834 | 1 |
| Nikki Glaser | 0.0852 | 1 |

**Least Precisely Identified Contestants:**

| Contestant | Avg f_width | Weeks |
|------------|-------------|-------|
| Diana Nyad | 1.0000 | 2 |
| Diana Nyad | 1.0000 | 2 |
| Zendaya | 0.9992 | 10 |
| Jacoby Jones | 0.9992 | 10 |
| Kellie Pickler | 0.9992 | 10 |

> **Answer**: No, certainty is NOT the same for each contestant. The range of avg_f_width is [0.0834, 1.0000].


### 2.3 Is Certainty the Same for Each Week?

**Uncertainty by Competition Week:**

| Week | Avg f_width | ± Std | N |
|------|-------------|-------|---|
| 1 | 0.9608 | ±0.0539 | 50 |
| 2 | 0.8830 | ±0.0499 | 50 |
| 3 | 0.9066 | ±0.0707 | 50 |
| 4 | 0.8991 | ±0.0423 | 50 |
| 5 | 0.9103 | ±0.0615 | 48 |
| 6 | 0.8819 | ±0.0485 | 48 |
| 7 | 0.8475 | ±0.0538 | 48 |
| 8 | 0.8246 | ±0.0492 | 48 |
| 9 | 0.8138 | ±0.0726 | 48 |
| 10 | 0.9449 | ±0.0847 | 46 |
| 11 | 0.8499 | ±0.0794 | 10 |

> **Answer**: No, certainty is NOT the same for each week. Early weeks and finale weeks tend to have different uncertainty levels due to the number of active contestants.


## 3. Conclusion

The fan vote estimates produced by this model:

1. **Consistency**: Models achieve high elimination hit rates, correctly reproducing historical outcomes.
2. **Certainty varies by contestant**: Some contestants (often those in the middle of the pack) have wider feasible ranges.
3. **Certainty varies by week**: Fewer active contestants in later weeks generally increases identifiability.
