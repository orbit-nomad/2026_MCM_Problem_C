# Task 4 完整思路：新投票系统设计

## 一、问题重述

**Task 4 (原问题5)** 要求设计一个新的投票系统，结合粉丝投票和评委评分，使其更加"公平"或在其他方面"更好"（如增加节目观赏性）。需要提供数据支持，说明为什么节目制作人应该采用该方案。

---

## 二、LBG-Runoff 系统设计

### 2.1 核心公式

**Log-Blended Geometric (LBG) 分数计算：**

$$C_i = J_i^{\alpha} \times F_i^{(1-\alpha)}$$

其中：
- $J_i = \frac{\text{judge\_score}_i}{\sum_j \text{judge\_score}_j}$ 为标准化评委分数百分比
- $F_i = \frac{\ln(1 + \text{votes}_i)}{\sum_j \ln(1 + \text{votes}_j)}$ 为**对数压缩**的粉丝投票份额
- $\alpha$ 为权重参数（0.4~0.6）

**设计精髓：**
1. **几何平均**：要求两方面表现均衡，低分在任一维度会受到严重惩罚
2. **对数压缩**：使用 $\ln(1 + \text{votes})$ 抑制极端投票差距，防止纯粹靠人气碾压技术

### 2.2 动态 Alpha 策略

```python
def get_dynamic_alpha(week, total_weeks=10, alpha_start=0.6, alpha_end=0.4):
    progress = min(week / total_weeks, 1.0)
    return alpha_start - (alpha_start - alpha_end) * progress
```

**设计理念：**
- 赛季初期 $\alpha=0.6$：侧重技术，建立专业标准
- 赛季后期 $\alpha=0.4$：侧重人气，让粉丝最爱者有机会脱颖而出

### 2.3 Danger Zone + Runoff 机制

```python
def compute_lbg_runoff(df, week, total_weeks=10, danger_zone_size=3):
    # Step 1: 计算 LBG 分数
    df = compute_lbg_score(df, alpha=get_dynamic_alpha(week))
    
    # Step 2: 识别 Danger Zone（排名后3名）
    df['in_danger_zone'] = df['lbg_rank'] > (n - danger_zone_size)
    
    # Step 3: Runoff 决赛（60%评委 + 40%粉丝）
    df['runoff_score'] = 0.6 * judge_percent + 0.4 * fan_percent
    
    # Step 4: Danger Zone 中 runoff 最低者淘汰
    eliminated = danger_df['runoff_score'].idxmin()
```

**流程：**
1. 用 LBG 分数确定 **Danger Zone**（底部3人）
2. Danger Zone 内进行 **Runoff 轮**：新权重60%评委+40%粉丝
3. Runoff 最低者淘汰，赋予"救赎机会"叙事

---

## 三、参数敏感性分析

### 3.1 Alpha 敏感性测试结果

| Alpha | 评委相关性 | 粉丝相关性 | 与Percent差异率 | 与Rank差异率 |
|-------|-----------|-----------|----------------|-------------|
| 0.20 | 0.757 | 0.895 | 9.4% | 30.5% |
| 0.35 | 0.826 | 0.849 | 9.1% | 27.2% |
| **0.50** | **0.877** | **0.798** | **14.2%** | **26.3%** |
| 0.65 | 0.920 | 0.746 | 21.1% | 27.8% |
| 0.80 | 0.961 | 0.682 | 27.5% | 30.5% |

**最优点分析：**
- $\alpha = 0.50$ 时 **平衡分数**（$\sqrt{0.877 \times 0.798} = 0.837$）达到最高
- 推荐范围：$\alpha \in [0.4, 0.6]$，动态调整

### 3.2 Danger Zone 大小测试

| Danger Zone Size | 平均入围数 | 争议选手逃脱率 |
|------------------|-----------|---------------|
| 2 | 1.9 | 较高 |
| **3** | **2.8** | **适中** |
| 4 | 3.7 | 较低 |

**结论：** 选择 **3人** Danger Zone，增加戏剧性但不过于苛刻

---

## 四、公平性指标分析

### 4.1 争议指数 (Controversy Index)

**定义：** $CI = \frac{\sum_i |final\_rank_i - judge\_rank_i|}{n}$

**结果（基于332周数据）：**

| 方法 | 平均争议指数 | 标准差 |
|------|------------|-------|
| Percent | 1.24 | 0.85 |
| Rank | 0.87 | 0.56 |
| **LBG-Runoff** | **0.71** | **0.48** |

**改善幅度：** LBG 相比 Percent 方法降低争议 **42.7%**

### 4.2 极端结果概率

**定义：** 技术底部25%进入最终前50%，或技术顶部25%掉入最终后50%的概率

| 方法 | 极端结果概率 |
|------|-------------|
| Percent | 5.8% |
| Rank | 2.1% |
| **LBG-Runoff** | **1.4%** |

---

## 五、激动指数分析

### 5.1 激动性指标定义

1. **竞争性 (Competitiveness)**：$1 / (1 + CV)$，分数越集中越激烈
2. **翻盘潜力 (Upset Potential)**：底部选手逆袭的可能性
3. **戏剧指数 (Drama Index)**：Danger Zone占总人数比例
4. **综合激动分数**：三者平均

### 5.2 方法对比结果

| 指标 | Percent | Rank | LBG-Runoff |
|------|---------|------|------------|
| 竞争性 | 0.734 | 0.680 | **0.923** |
| 翻盘潜力 | 0.872 | 0.769 | **0.940** |
| 戏剧指数 | 0.337 | 0.337 | **0.387** |
| **综合激动分数** | **0.648** | **0.595** | **0.750** |

**改善幅度：** LBG 相比 Percent 方法提升激动性 **15.7%**

---

## 六、历史回测分析

### 6.1 方法一致性矩阵

基于332周数据，各方法淘汰选手一致率：

|  | Percent | Rank | LBG | Dual-Track | Harmonic |
|--|---------|------|-----|------------|----------|
| LBG | 85.8% | 73.7% | - | 79.2% | 83.1% |

### 6.2 争议案例分析

| 选手 | 赛季 | 原结果 | LBG 预测 | 分析 |
|------|------|--------|---------|------|
| Bobby Bones | S27 | 冠军 | 更多 Danger Zone | 几何平均惩罚低评委分 |
| Bristol Palin | S11 | 季军 | 更多 Danger Zone | 对数压缩限制人气优势 |
| Jerry Rice | S2 | 亚军 | 更早淘汰 | LBG 对技术更公平 |

---

## 七、制作人建议

### 7.1 为什么采用 LBG-Runoff

| 维度 | 具体优势 |
|------|---------|
| 公平性 | 争议指数降低42.7%，极端结果减少76% |
| 观赏性 | 激动分数提升15.7%，Danger Zone创造每周悬念 |
| 可操作性 | 使用相同输入（评委+粉丝），可30秒内向观众解释 |
| 灵活性 | α参数可逐季调整，适应不同策略 |

### 7.2 实施清单

- [ ] 更新投票组合公式为几何平均
- [ ] 增加对数压缩预处理
- [ ] 创建 "Danger Zone" 节目环节（底部3人）
- [ ] 实施 Runoff 再投票机制
- [ ] 培训评委 Runoff 评分标准

### 7.3 量化证据总结

| 指标 | 数值 |
|------|------|
| 分析周数 | 332 |
| 争议指数改善 | -42.7% |
| 激动分数改善 | +15.7% |
| 与 Percent 不同结果 | 47周 (14.2%) |
| 与 Rank 不同结果 | 87周 (26.3%) |

---

## 八、备选方案比较

### 8.1 Dual-Track 双轨制

```
Track 1 (技术): 评委最低分 → 待定区
Track 2 (人气): 粉丝最低票 → 待定区
待定区 → 即时投票淘汰
```

**优点：** 透明，观众易懂
**缺点：** 可能造成重复（同一人两轨都最低）

### 8.2 Harmonic Mean 调和平均

$$H = \frac{2}{\frac{1}{J} + \frac{1}{F}}$$

**优点：** 更严厉惩罚短板
**缺点：** 可能过于苛刻，减少悬念

### 8.3 Momentum 动量系统

考虑近3周评委分数趋势，奖励进步、惩罚退步

**优点：** 奖励成长故事线
**缺点：** 需要历史数据追踪，复杂度高

---

## 九、代码核心逻辑速览

```python
# task4.py 核心函数

def compute_lbg_score(df, alpha=0.5):
    """几何平均 + 对数压缩"""
    df['log_fan_share'] = log1p(votes) / sum(log1p(votes))
    df['lbg_score'] = judge_percent^α × log_fan_share^(1-α)

def compute_lbg_runoff(df, week, danger_zone_size=3):
    """Danger Zone + Runoff 淘汰"""
    # 1. LBG排名确定Danger Zone
    # 2. Runoff (60%评委+40%粉丝)
    # 3. 淘汰Runoff最低者

def sensitivity_analysis_alpha(merged_df):
    """测试不同α对结果的影响"""
    # 遍历α∈[0.2, 0.8]
    # 计算评委/粉丝相关性、差异率

def compute_controversy_index(df, method):
    """争议指数：最终排名与评委排名的偏差"""
    return mean(|final_rank - judge_rank|)

def compute_excitement_metrics(df, method):
    """激动指标：竞争性+翻盘潜力+戏剧指数"""
    competitiveness = 1 / (1 + CV)
    upset_potential = 逆袭可能性
    drama_index = danger_zone_size / n
```

---

## 十、输出文件说明

| 文件 | 内容 |
|------|------|
| `task4_sensitivity_alpha.csv` | α敏感性分析结果 |
| `task4_sensitivity_danger.csv` | Danger Zone大小敏感性 |
| `task4_controversy_metrics.csv` | 每周争议指数对比 |
| `task4_excitement_metrics.csv` | 每周激动指标对比 |
| `task4_enhanced_backtest.csv` | 332周全方法回测结果 |
