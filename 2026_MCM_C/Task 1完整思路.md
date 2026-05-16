# Task 1 完整思路：粉丝投票份额估计模型

## 一、问题概述

根据 `problem.md`，Task 1 的核心要求是：

1. **建立数学模型估计粉丝投票份额**（fan votes 是未知的秘密数据）
2. **验证模型一致性**：估计的投票是否能正确预测每周的淘汰结果？
3. **量化不确定性**：估计值的置信度如何？是否对每个选手/每周都一样？

---

## 二、核心建模思路

### 2.1 问题的数学形式化

**已知数据：**
- 评委分数 $S_J^{(i,w)}$：选手 $i$ 在第 $w$ 周的评委总分
- 淘汰结果：每周被淘汰的选手
- 投票规则（按百分比或按排名）

**未知变量：**
- 粉丝投票份额 $f_i^{(w)} \in [0,1]$，满足 $\sum_{i \in \text{active}} f_i^{(w)} = 1$

**目标：** 估计 $f_i^{(w)}$，使得淘汰约束被满足，且符合合理的先验假设

---

## 三、根据投票规则的分类建模

代码根据历史上不同赛季使用的投票规则，设计了两套核心模型：

### 3.1 百分比规则模型（Percentage-Based, S3-S27）

**规则机制：**

$$S_{\text{combined}}^{(i,w)} = p_J^{(i,w)} + f_i^{(w)}$$

其中 $p_J^{(i,w)} = \frac{S_J^{(i,w)}}{\sum_k S_J^{(k,w)}}$ 是评委分数百分比

被淘汰的选手是综合分数最低的选手。

**核心求解器：`solve_percent_smooth`（第787-919行）**

这是一个**二次规划（QP）问题**：

$$\min_{f, \varepsilon} \quad \underbrace{\sum_{w=2}^{W}\|f_w - f_{w-1}\|^2}_{\text{时序平滑}} + \lambda \cdot \underbrace{\sum_w \|f_w - \hat{f}_w\|^2}_{\text{先验正则}} + \rho \cdot \underbrace{\|\varepsilon\|^2}_{\text{松弛惩罚}}$$

**约束条件：**

1. **归一化约束**：$\sum_{i \in \text{active}_w} f_i^{(w)} = 1$

2. **非活跃约束**：$f_i^{(w)} = 0$ 对于已淘汰选手

3. **淘汰约束**（关键约束）：对于每周被淘汰的选手 $e$ 和存活选手 $k$：
   
   $$f_e^{(w)} - f_k^{(w)} \leq p_J^{(k,w)} - p_J^{(e,w)} + \varepsilon_w$$
   
   这保证了综合分数 $p_J^{(e)} + f_e \leq p_J^{(k)} + f_k$（允许小的松弛）

**代码实现：**
```python
# 第854-859行: 目标函数
def objective(x: np.ndarray) -> float:
    f, eps = unpack(x)
    smooth = float(np.sum((f[1:] - f[:-1]) ** 2))  # 时序平滑
    prior = float(np.sum((f - fhat) ** 2))          # 先验惩罚
    slack = float(np.sum(eps**2))                   # 松弛惩罚
    return smooth + lambda_prior * prior + slack_penalty * slack
```

---

### 3.2 排名规则模型（Rank-Based, S1-S2, S28-S34）

**规则机制：**

$$R_{\text{combined}}^{(i,w)} = R_J^{(i,w)} + R_F^{(i,w)}$$

其中 $R_J$ 是评委排名，$R_F$ 是粉丝排名（由粉丝份额决定）

被淘汰的选手是综合排名最高（最差）的选手。

**核心求解器：`solve_rank_greedy_smooth_season`（第1861-1948行）**

采用两阶段方法：

**第一阶段：贪婪求解（`solve_rank_greedy_week`, 第1135-1227行）**

```python
# 第1213-1219行: 贪婪调整确保淘汰约束
elim = eliminated_set(panel_s, int(w))
if elim:
    e0 = elim[0]
    worst = sorted(active_names, key=lambda n: combined_rank(n), reverse=True)[0]
    if worst != e0:
        rF[e0], rF[worst] = rF[worst], rF[e0]  # 交换排名
```

对于 S28-31 的"评委拯救"机制，使用 `bottom_two_set` 数据调整约束。

**第二阶段：跨周平滑**

```python
# 第1915-1939行: 邻居平滑
for _ in range(n_passes):
    for t in range(W):
        neighbor = (F[t-1] + F[t+1]) / 2  # 相邻周平均
        mixed = (F0[t] + gamma * neighbor) / (1 + gamma)
        F_new[t] = normalize_nonneg(mixed, mask=active)
```

---

## 四、先验构建（Prior Share）

**`prior_share` 函数（第673-784行）** 整合多个信息源作为先验：

$$\text{Prior} \propto \exp(\beta \cdot \text{score})^{w_1} \cdot (\Delta P)^{w_2} \cdot (\text{dev})^{w_3}$$

| 成分 | 描述 | 权重 |
|------|------|------|
| **表演分数** | 评委分数 z-score | 基础权重 |
| **热度变化量 ΔP** | 赛季后热度 - 赛季前基线热度（Google Trends）| 0.3 |
| **地区发展度** | 发达地区选手可能更受美国观众欢迎 | 0.1 |

**热度变化量计算（第244-329行）：**

```python
def compute_contestant_popularity_change(...):
    # 基线热度：首播前3个月的平均搜索热度
    baseline = trends[premiere - 3months : premiere].mean()
    # 赛季后热度：首播后6个月的平均热度
    post_popularity = trends[premiere : premiere + 6months].mean()
    return post_popularity - baseline
```

热度变化量定义：
- **赛季前基线热度**：首播前三个月的平均 Google 搜索热度
- **赛季后热度**：首播后六个月的平均热度
- **热度变化量** $\Delta P = P_{\text{post}} - P_{\text{baseline}}$

---

## 五、一致性评估

**`evaluate_consistency` 函数（第1602-1746行）** 回答问题：*"模型是否正确预测了淘汰结果？"*

### 5.1 一致性指标

| 指标 | 计算方法 | 含义 |
|------|----------|------|
| **Elimination Hit Rate** | 预测最差 = 实际淘汰 的周数比例 | 核心一致性指标 |
| **Bottom-2 Match Rate** | 预测的最差两位 = 实际最差两位（S28-31）| 评委拯救赛季专用 |
| **Kendall's Tau** | 最终名次的排名相关系数 | 整季一致性 |
| **Spearman's Rho** | 另一种排名相关系数 | 整季一致性 |
| **Elimination Margin** | 最差与次差的分数差 | 预测置信度 |

**Kendall's Tau 计算公式：**

$$\tau = \frac{C - D}{\frac{n(n-1)}{2}}$$

其中 $C$ 是一致对数，$D$ 是不一致对数。

**Spearman's Rho 计算公式：**

$$\rho = 1 - \frac{6\sum d_i^2}{n(n^2 - 1)}$$

其中 $d_i$ 是第 $i$ 个选手的排名差。

**代码实现（百分比规则）：**
```python
# 第1645-1660行
df_w["S"] = df_w["judges_percent"] + df_w["fan_share"]
df_sorted = df_w.sort_values("S", ascending=True)
pred = df_sorted.head(n_elim)["celebrity_name"].tolist()
elim_hits += int(set(pred) == set(actual_elim))

# 计算淘汰边际
margin = second_worst_S - worst_S
margins.append(margin)
```

---

## 六、不确定性量化

### 6.1 可识别性边界（Identifiability Bounds）

**`uncertainty_bounds_percent_week`（第1749-1828行）** 通过**线性规划**找到每个选手份额的可行区间：

$$f_i^{\min} = \min_{f} f_i \quad \text{s.t. 所有约束成立}$$

$$f_i^{\max} = \max_{f} f_i \quad \text{s.t. 所有约束成立}$$

**不确定性宽度：**

$$\text{width}_i = f_i^{\max} - f_i^{\min}$$

```python
# 第1809-1827行
for j in idx_active:
    c = np.zeros(N)
    c[j] = 1.0
    rmin = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq)  # 最小化
    rmax = linprog(c=-c, ...)  # 最大化
    f_width = fmax - fmin  # 不确定性宽度
```

**输出指标：**
- `f_width`：份额的可行区间宽度
- `pct_well_identified`：`f_width < 0.3` 的比例

### 6.2 Bootstrap 不确定性

**`bootstrap_rank_greedy`（第1951-2012行）** 通过重采样评估估计的稳定性：

```python
for b in range(n_boot):
    dfb = panel_s.copy()
    dfb["judges_rank"] += np.random.normal(0, noise_std)  # 扰动评委排名
    sh = solve_rank_greedy_smooth_season(dfb, ...)
    draws.append(sh)

# 汇总统计
g = dd.groupby([...])["fan_share"].agg(
    fan_share_mean="mean",
    fan_share_std="std",
    fan_share_p05=lambda s: np.quantile(s, 0.05),
    fan_share_p95=lambda s: np.quantile(s, 0.95),
)
```

**Bootstrap 输出指标：**
- `fan_share_mean`：均值估计
- `fan_share_std`：标准差（不确定性度量）
- `fan_share_p05`, `fan_share_p95`：90% 置信区间

---

## 七、模型输出与结果

**`run_all` 函数（第2240-2443行）** 统一运行所有模型并输出：

| 输出文件 | 内容 |
|----------|------|
| `task1_fan_share_*.csv` | 每个 (season, week, celebrity) 的估计 fan_share |
| `task1_metrics_*.csv` | 一致性指标（hit rate, Kendall tau 等）|
| `task1_uncertainty_*.csv` | 不确定性边界 (f_min, f_max, f_width) |
| `task1_summary_report.csv` | 综合报告 |

---

## 八、逻辑流程图

```
┌─────────────────────────────────────────────────────────────────┐
│                        Task1.py 整体流程                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. 数据加载                                                     │
│     ├─ contestants_features.csv (评委分数、淘汰结果)              │
│     ├─ bottom_two_parsed.csv (评委拯救赛季的最差两位)            │
│     ├─ Google Trends 热度数据                                   │
│     └─ 播出时间表、国家发展程度                                  │
│                                                                  │
│  2. 先验构建 (prior_share)                                       │
│     ├─ 表演分数 → 软化后的分数份额                               │
│     ├─ 热度变化量 ΔP → 影响力指标                                │
│     └─ 加权几何平均                                              │
│                                                                  │
│  3. 模型求解                                                     │
│     ├─ S3-S27: PercentSmooth (QP 优化)                          │
│     │     └─ 约束: 淘汰选手综合分最低                            │
│     └─ S1-2, S28-34: RankGreedySmooth (贪婪+平滑)               │
│           ├─ 贪婪确保淘汰约束                                    │
│           └─ 跨周平滑保证连续性                                  │
│                                                                  │
│  4. 一致性评估 (evaluate_consistency)                            │
│     ├─ Elimination Hit Rate                                      │
│     ├─ Bottom-2 Match Rate                                       │
│     ├─ Kendall's Tau / Spearman's Rho                            │
│     └─ Elimination Margin                                        │
│                                                                  │
│  5. 不确定性量化                                                 │
│     ├─ LP 边界 (f_min, f_max)                                   │
│     └─ Bootstrap 置信区间                                        │
│                                                                  │
│  6. 输出报告                                                     │
│     └─ fan_share, metrics, uncertainty, summary                  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 九、关键创新点

1. **差异化建模**：根据投票规则（百分比 vs 排名）采用不同的数学模型

2. **时序平滑**：粉丝投票份额应该是平稳变化的，通过 $\|f_w - f_{w-1}\|^2$ 惩罚项实现

3. **多源先验**：结合 Google Trends 热度变化、评委分数、地区发展度

4. **软约束**：引入松弛变量 $\varepsilon$ 允许小的约束违反，提高可行性

5. **全面的不确定性量化**：同时使用可识别性边界（LP）和 Bootstrap 两种方法

---

## 十、数学符号汇总

| 符号 | 含义 |
|------|------|
| $f_i^{(w)}$ | 选手 $i$ 在第 $w$ 周的粉丝投票份额 |
| $S_J^{(i,w)}$ | 选手 $i$ 在第 $w$ 周的评委总分 |
| $p_J^{(i,w)}$ | 选手 $i$ 在第 $w$ 周的评委分数百分比 |
| $R_J^{(i,w)}$ | 选手 $i$ 在第 $w$ 周的评委排名 |
| $R_F^{(i,w)}$ | 选手 $i$ 在第 $w$ 周的粉丝排名 |
| $\hat{f}_w$ | 第 $w$ 周的先验份额估计 |
| $\varepsilon_w$ | 第 $w$ 周的松弛变量 |
| $\Delta P$ | 热度变化量 |
| $\lambda$ | 先验正则化系数 |
| $\rho$ | 松弛惩罚系数 |
| $\gamma$ | 平滑系数 |

---

## 十一、回答题目要求

### Q1: 模型是否正确估计了导致每周淘汰结果的粉丝投票？

**回答方式：** 使用 `elimination_hit_rate` 指标

- 如果 hit rate = 100%，说明模型估计的粉丝份额在所有周都能正确预测淘汰
- 实际中由于数据噪声，hit rate 可能略低于 100%

### Q2: 一致性的度量是什么？

**提供的度量指标：**
1. **Elimination Hit Rate**：淘汰预测正确率
2. **Kendall's Tau**：与最终名次的排名相关性
3. **Spearman's Rho**：另一种排名相关性
4. **Elimination Margin**：预测的置信边际

### Q3: 估计的确定性如何？是否对每个选手/每周都相同？

**回答方式：**
1. **可识别性边界** `f_width`：不同选手/周的 `f_width` 可能不同
   - 宽度小 → 高确定性
   - 宽度大 → 低确定性
   
2. **Bootstrap 标准差** `fan_share_std`：反映估计的稳定性

3. **确定性不总是相同的**：
   - 竞争激烈的周（分数接近）→ 不确定性高
   - 淘汰选手明显落后的周 → 不确定性低
