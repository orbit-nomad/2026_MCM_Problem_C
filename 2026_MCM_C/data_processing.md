# 数据处理说明（Task 1 相关）

本文补充说明 `2026_MCM_C/src/task1.py` 中两类关键处理：

1. 收视率（`viewers_millions`）数据如何被使用（是否“插值/差值”）。
2. 得分（`total_score` / `total_score_zscore`）如何进行（或如何使用已给出的）Z-score 标准化，并如何进入模型计算。

---

## 1. 收视率（viewers_millions）是否做了“插值/差值”？

结论：`task1.py` **没有对收视率做线性插值（interpolation）或差值补全**。

在 `task1.py` 中，收视率的用途主要是：

- 读取并做类型清洗（`load_viewers()`）。
- 按 `(season, week)` 聚合（如果同一周有多集，则生成 `sum / mean / max / perf` 四种“周收视率代表值”）。
- 用 `viewers_millions * 1e6 * votes_per_viewer` 把收视率换算成“总票数”估计（`estimate_total_votes()`），再与 `fan_share` 相乘得到选手票数估计（`write_contestant_vote_estimates()`）。

### 1.1 读取与清洗：`load_viewers()`

`load_viewers()` 会把：

- `season`、`week` 转成数值（缺失则为 `Int64` 的 NA）。
- `air_date` 转成日期。
- `viewers_millions` 转成数值（无法解析的变为 `NaN`）。

这一步是“清洗”，不是插值补齐。

### 1.2 “收视率 → 总票数”估计：`estimate_total_votes()`

在脚本中，总票数估计公式为：

> `total_votes = viewers_millions * 1_000_000 * votes_per_viewer`

其中 `votes_per_viewer` 在命令行参数里给出三档（low / mid / high），用于做敏感性分析。

### 1.3 按周聚合：`write_total_votes_estimates()`

如果原始 `viewers_millions.csv` 是“按集（episode）记录”的，那么同一 `(season, week)` 可能出现多行（多集）。脚本会聚合得到：

- `viewers_millions_sum`：该周多集收视率求和
- `viewers_millions_mean`：该周多集收视率均值
- `viewers_millions_max`：该周多集收视率最大值
- `viewers_millions_perf`：该周**最早**播出那一集的收视率（按 `air_date` 升序取第一条）

随后对每一种聚合口径再计算三档总票数：

- `total_votes_low_{method}`
- `total_votes_mid_{method}`
- `total_votes_high_{method}`

其中 `method ∈ {sum, mean, max, perf}`。

### 1.4 具体例子（脚本当前逻辑 = 聚合，不是插值）

假设 `viewers_millions.csv` 中同一周两集：

| season | week | air_date    | viewers_millions |
|------:|-----:|-------------|-----------------:|
| 10    | 3    | 2011-04-04  | 15.0 |
| 10    | 3    | 2011-04-05  | 14.0 |

聚合得到：

- `viewers_millions_sum = 15.0 + 14.0 = 29.0`
- `viewers_millions_mean = (15.0 + 14.0) / 2 = 14.5`
- `viewers_millions_max = 15.0`
- `viewers_millions_perf = 15.0`（最早播出那集）

若取 `votes_per_viewer_mid = 1.0`，则：

- `total_votes_mid_sum  = 29.0 * 1e6 * 1.0 = 29,000,000`
- `total_votes_mid_perf = 15.0 * 1e6 * 1.0 = 15,000,000`

### 1.5 如果想要“插值/差值补齐缺失周”，应当是什么样？

`task1.py` 当前不会做这一步：缺失周会保持 `NaN`。

线性插值（以“按赛季、按周”为序列）常见做法是：若 week=2 缺失，而 week=1 与 week=3 已知：

- week1 = 12.0
- week3 = 16.0

则 week2 的线性插值为：

> `week2 = 12.0 + (16.0 - 12.0) * (2 - 1) / (3 - 1) = 14.0`

如果需要把该插值逻辑真正加入项目，应明确：

- 插值是在“按集数据”层面插，还是先聚合成周数据再插？
- 插值范围：仅在同一赛季内插值，还是跨赛季？
- 边界缺失（赛季开头/结尾缺失）如何处理（前向/后向填充或不填）？

---

## 2. 得分与收视率的 Z-score 标准化：脚本里如何做/如何用？

### 2.1 Z-score 的定义

对一组原始数值 `x`（例如同一周所有选手的原始得分 `total_score`），其 Z-score 定义为：

- 均值：`μ = mean(x)`
- 标准差：`σ = std(x)`
- Z-score：`z = (x - μ) / σ`

Z-score 的含义：以“多少个标准差”衡量某个值相对平均水平的偏离程度。

### 2.2 得分 Z-score：`task1.py` 的实际做法

结论：`task1.py` **不在脚本内计算** `total_score` 的 Z-score；它是**直接使用数据中已存在的列** `total_score_zscore`。

在 `prior_share()` 等处，分数取值逻辑是：

- 若 `total_score_zscore` 非空，则用它；
- 否则退回使用 `total_score`。

这意味着：Z-score 的计算很可能发生在更上游的数据准备阶段，而不是 `task1.py` 内部。

### 2.3 具体例子：得分 → Z-score

某一周 3 位选手原始得分为：

- `x = [24, 30, 36]`

则：

- `μ = 30`
- `σ = 6`
- `z = [(24-30)/6, (30-30)/6, (36-30)/6] = [-1, 0, 1]`

### 2.4 脚本如何把 Z-score（或原始得分）变成“先验投票份额”

在 `prior_share()` 内，得分不会直接当作份额，而是先做指数映射再归一化：

1. 指数映射：`raw_score = exp(beta * score)`（并对 `beta * score` 做截断避免数值爆炸）
2. 归一化：`share_score = raw_score / sum(raw_score)`（仅对当周活跃选手归一化）

沿用上面的 Z-score 例子（`beta = 1`）：

- `exp([-1, 0, 1]) ≈ [0.368, 1.000, 2.718]`
- 归一化份额约为：
  - `[0.368, 1.000, 2.718] / (0.368 + 1.000 + 2.718)`
  - `≈ [0.090, 0.245, 0.665]`

含义：Z-score 越高，指数放大后分到的“先验份额”越大。

---

## 3. 收视率的 Z-score 标准化：脚本里是否使用？

结论：`task1.py` **没有对** `viewers_millions` **做 Z-score 标准化**；它只用于线性换算成总票数估计（见第 1.2 节）。

如果希望收视率也做 Z-score（例如为了把“收视率异常高/低的周”标准化到可比较尺度），计算方法与第 2.1 节完全一致：

例：某赛季三周收视率（百万）：

- `x = [10, 15, 20]`，`μ = 15`，`σ = 5`
- Z-score：`z = [-1, 0, 1]`

是否要在模型中使用收视率 Z-score，需要进一步明确用途（例如：作为某周总票数的修正因子、或作为不确定性权重等）。
