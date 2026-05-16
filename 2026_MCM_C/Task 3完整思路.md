# Task 3 完整思路：人口统计学与专业舞者影响分析

## 一、问题陈述

**题目原文（Problem 3/Task 4）：**
> Use the data including your fan vote estimates to develop a model that analyzes the impact of various pro dancers as well as characteristics for the celebrities available in the data (age, industry, etc). How much do such things impact how well a celebrity will do in the competition? Do they impact judges scores and fan votes in the same way?

**问题分解：**
1. **量化人口统计学特征的影响**：分析年龄、职业行业、国籍等因素对比赛表现的影响程度
2. **量化专业舞者的影响**：分析不同专业舞者搭配对选手表现的影响
3. **比较影响差异**：评估这些因素对评委评分 vs 粉丝投票的影响是否相同

---

## 二、整体建模思路

### 2.1 模型框架

`task3.py` 采用**双模型比较框架**，同时构建：

1. **评委评分模型（Judges Model）**：因变量为 `logit(judges_percent)`
2. **粉丝投票模型（Fan Model）**：因变量为 `logit(fan_share)`

通过比较两个模型中相同自变量的系数，可以回答"这些因素对评委和粉丝的影响是否相同"。

### 2.2 为什么使用 Logit 变换？

评委评分比例和粉丝投票份额都是**有界比例数据**（范围 [0,1]），直接用线性回归会导致：
- 预测值可能超出 [0,1] 范围
- 异方差问题

因此采用 **Logit 变换**：

$$\text{logit}(p) = \ln\left(\frac{p}{1-p}\right)$$

变换后的因变量取值范围为 $(-\infty, +\infty)$，更适合线性回归。

---

## 三、数据准备与特征工程

### 3.1 数据加载与合并

```python
def load_and_merge_data():
    # 加载主数据文件
    merged_df = pd.read_csv(PROCESSED_DIR / "merged_data.csv")
    fan_votes_df = pd.read_csv(PROCESSED_DIR / "estimated_fan_votes_final.csv")
    
    # 合并 fan_share（Task 1 估计的粉丝投票份额）
    df = merged_df.merge(
        fan_votes_df[['season', 'week', 'celebrity_name', 'fan_share']],
        on=['season', 'week', 'celebrity_name'],
        how='left'
    )
    
    # 过滤有效数据：仅保留活跃周次 & 有有效数据的行
    df = df[df['active_this_week'] == 1]
    df = df[df['judges_percent'].notna()]
    df = df[df['fan_share'].notna()]
```

### 3.2 专业舞者特征构建

```python
def create_pro_dancer_features(df):
    # 1. 累计经验：该专业舞者在本季之前参加过多少季
    pro_stats['pro_seasons_prior'] = pro_stats.groupby('ballroom_partner').cumcount()
    
    # 2. 历史胜率：该专业舞者之前赛季进入前三名的比例
    pro_stats['is_top3'] = (pro_stats['placement'] <= 3).astype(int)
    pro_stats['pro_top3_rate'] = pro_stats.groupby('ballroom_partner')['is_top3'].transform(
        lambda x: x.shift(1).expanding().mean()
    ).fillna(0)
```

**关键特征解释：**
| 特征 | 含义 | 计算方式 |
|------|------|----------|
| `pro_seasons_prior` | 专业舞者此前参赛季数 | 按赛季累加计数 |
| `pro_top3_rate` | 专业舞者历史进入前三名率 | 截止到上一季的累计胜率 |

### 3.3 人口统计学特征准备

```python
def prepare_features(df):
    # 1. 年龄中心化（便于解释系数）
    age_mean = df['celebrity_age_during_season'].mean()
    df['age_centered'] = df['celebrity_age_during_season'] - age_mean
    df['age_squared'] = df['age_centered'] ** 2  # 检测非线性效应
    
    # 2. 国籍二元变量
    df['is_us'] = (df['celebrity_homecountry/region'] == 'United States').astype(int)
    
    # 3. 投票方法标记
    df['is_percentage_voting'] = (df['voting_method'] == 'percentage-based').astype(int)
```

### 3.4 类别变量编码

```python
def encode_categorical_features(df):
    # 1. 行业分类（合并小类别）
    industry_counts = df['celebrity_industry'].value_counts()
    major_industries = industry_counts[industry_counts >= 20].index.tolist()
    df['industry_group'] = df['celebrity_industry'].apply(
        lambda x: x if x in major_industries else 'Other'
    )
    
    # 2. 专业舞者分类（高频专业舞者单独编码）
    pro_counts = df['ballroom_partner'].value_counts()
    top_pros = pro_counts[pro_counts >= 30].index.tolist()
    df['pro_group'] = df['ballroom_partner'].apply(
        lambda x: x if x in top_pros else 'Other_Pro'
    )
    
    # 3. 生成虚拟变量（One-Hot Encoding）
    industry_dummies = pd.get_dummies(df['industry_group'], prefix='ind', drop_first=True)
    pro_dummies = pd.get_dummies(df['pro_group'], prefix='pro', drop_first=True)
    
    # 4. 固定效应（赛季 & 周次）
    season_dummies = pd.get_dummies(df['season'], prefix='season_fe', drop_first=True)
    week_dummies = pd.get_dummies(df['week'], prefix='week_fe', drop_first=True)
```

---

## 四、核心模型：OLS 回归分析

### 4.1 模型设定

**特征集合：**
```python
base_features = [
    'age_centered',         # 年龄（中心化）
    'age_squared',          # 年龄的平方项
    'is_us',                # 是否美国籍
    'is_percentage_voting', # 投票方法
    'n_remaining',          # 当周剩余选手数
    'pro_seasons_prior',    # 专业舞者经验
    'pro_top3_rate',        # 专业舞者历史胜率
    'avg_score_zscore'      # 控制变量：实际表演得分标准化
]
feature_cols = base_features + industry_dummies  # 加上行业虚拟变量
```

### 4.2 OLS 模型构建

```python
def build_ols_model(df, outcome_col, feature_cols, name="Model"):
    X = df[feature_cols].copy()
    y = df[outcome_col].copy()
    
    # 添加常数项
    X = sm.add_constant(X)
    
    # 使用 HC3 稳健标准误（解决异方差问题）
    model = sm.OLS(y, X).fit(cov_type='HC3')
    
    return model
```

**两个核心模型：**
1. **评委模型**：`logit_judges ~ features`
2. **粉丝模型**：`logit_fan ~ features`

### 4.3 系数差异检验

关键问题：同一因素对评委和粉丝的影响是否显著不同？

```python
def compare_ols_coefficients(judges_model, fan_model, feature_cols):
    for var in feature_cols:
        j_coef = judges_model.params.get(var)  # 评委模型系数
        j_se = judges_model.bse.get(var)        # 评委模型标准误
        f_coef = fan_model.params.get(var)      # 粉丝模型系数
        f_se = fan_model.bse.get(var)            # 粉丝模型标准误
        
        # Z检验：检验两个系数是否显著不同
        diff = j_coef - f_coef
        diff_se = np.sqrt(j_se**2 + f_se**2)
        z_stat = diff / diff_se
        diff_pval = 2 * (1 - norm.cdf(abs(z_stat)))
```

**Z检验原理：**
$$Z = \frac{\beta_{\text{judges}} - \beta_{\text{fan}}}{\sqrt{\text{SE}_{\text{judges}}^2 + \text{SE}_{\text{fan}}^2}}$$

若 $|Z| > 1.96$（即 $p < 0.05$），则认为该因素对评委和粉丝的影响**显著不同**。

---

## 五、行业影响分析：Odds Ratio

### 5.1 为什么使用 Odds Ratio？

由于因变量经过 Logit 变换，行业系数 $\beta$ 可以转化为 **优势比（Odds Ratio）**：

$$\text{OR} = e^{\beta}$$

**解释：**
- OR > 1：该行业相比基准行业（Actor）有更高的评分/投票概率
- OR < 1：该行业相比基准行业有更低的评分/投票概率
- OR = 1：与基准行业无差异

### 5.2 计算实现

```python
def compute_industry_odds_ratios(model, industry_cols, model_name="Model"):
    for var in industry_cols:
        coef = model.params.get(var)
        se = model.bse.get(var)
        pval = model.pvalues.get(var)
        
        odds_ratio = np.exp(coef)
        
        # 95% 置信区间
        ci_lower = np.exp(coef - 1.96 * se)
        ci_upper = np.exp(coef + 1.96 * se)
        
        # 百分比解释
        if odds_ratio > 1:
            interpretation = f"+{(odds_ratio - 1) * 100:.1f}% odds vs Actor"
        else:
            interpretation = f"-{(1 - odds_ratio) * 100:.1f}% odds vs Actor"
```

---

## 六、专业舞者效应相关性分析

### 6.1 核心问题

> "Do they impact judges scores and fan votes in the same way?"

对于**专业舞者身份**这一因素，我们需要检验：
- 那些能够提升评委评分的专业舞者，是否也能提升粉丝投票？

### 6.2 分析方法

```python
def analyze_pro_dancer_correlation(judges_model, fan_model, pro_cols):
    pro_effects = []
    
    for pro_var in pro_cols:
        j_coef = judges_model.params.get(pro_var)  # 该舞者对评委评分的效应
        f_coef = fan_model.params.get(pro_var)      # 该舞者对粉丝投票的效应
        
        pro_effects.append({
            'pro_dancer': pro_name,
            'judges_effect': j_coef,
            'fan_effect': f_coef,
            'effect_diff': j_coef - f_coef
        })
    
    # 计算 Pearson 相关系数
    correlation, p_value = pearsonr(
        pro_effects_df['judges_effect'], 
        pro_effects_df['fan_effect']
    )
```

### 6.3 相关性解释

| 相关系数 $r$ | 解释 |
|--------------|------|
| $r > 0.5$ | 强正相关：能提升评委评分的舞者也能提升粉丝投票 |
| $0.3 < r \le 0.5$ | 中等正相关：有一定重叠但不完全一致 |
| $0 < r \le 0.3$ | 弱正相关：专业舞者对评委和粉丝的影响基本独立 |
| $r \le 0$ | 无/负相关：专业舞者对评委和粉丝的影响方向相反 |

---

## 七、表现模型：place_pct 回归

### 7.1 目的

量化**人口统计学特征 + 专业舞者经验能解释多少最终排名的变异**。

### 7.2 因变量构造

```python
# 归一化排名：place_pct = (N_s - placement) / (N_s - 1)
# 其中 N_s 是该赛季选手总数
# place_pct = 1 表示第一名，place_pct = 0 表示最后一名
df['place_pct'] = (season_sizes - df['placement']) / (season_sizes - 1)
```

### 7.3 模型比较

| 模型 | 包含变量 | R² | 解释 |
|------|----------|-----|------|
| 基准模型 | 人口统计学 + 专业舞者特征 | ~30% | 先天因素能解释的表现变异 |
| 完整模型 | 基准 + 评委份额 + 粉丝份额 | ~65% | 加入表演机制变量后的解释力 |

**关键结论：** 
- R² 提升 = 评委和粉丝投票在决定排名中的额外解释力
- 基准 R² = 人口统计学因素的"天花板"影响

---

## 八、机器学习模型对比

### 8.1 三种模型

| 模型 | 特点 | 优势 |
|------|------|------|
| **XGBoost** | 梯度提升树，能捕获非线性交互 | 预测精度高 |
| **Random Forest** | 随机森林，集成多棵决策树 | 特征重要性稳定 |
| **Ridge Regression** | L2 正则化线性回归 | 可解释性强 |

### 8.2 交叉验证

```python
def compare_ml_models(X, y_judges, y_fan, feature_names):
    # 5折交叉验证
    xgb_j_scores = cross_val_score(xgb_model, X, y_j, cv=5, scoring='r2')
    rf_j_scores = cross_val_score(rf_model, X, y_j, cv=5, scoring='r2')
    ridge_j_scores = cross_val_score(ridge_model, X_scaled, y_j, cv=5, scoring='r2')
    
    # 对粉丝模型同样操作
    ...
```

### 8.3 特征重要性归一化比较

```python
importance_df = pd.DataFrame({
    'feature': feature_names,
    'xgb_importance': xgb_model.feature_importances_,
    'rf_importance': rf_model.feature_importances_,
    'ridge_abs_coef': np.abs(ridge_model.coef_)
})

# 归一化为百分比
importance_df['xgb_norm'] = importance_df['xgb_importance'] / importance_df['xgb_importance'].sum()
importance_df['rf_norm'] = importance_df['rf_importance'] / importance_df['rf_importance'].sum()
importance_df['ridge_norm'] = importance_df['ridge_abs_coef'] / importance_df['ridge_abs_coef'].sum()
```

---

## 九、SHAP 可解释性分析

### 9.1 什么是 SHAP？

**SHAP (SHapley Additive exPlanations)** 基于博弈论中的 Shapley 值，为每个预测分配每个特征的贡献值。

$$\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!(|F|-|S|-1)!}{|F|!} [f(S \cup \{j\}) - f(S)]$$

### 9.2 SHAP 值计算

```python
def compute_shap_values(model, X, name="Model"):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    # 每个特征的平均绝对 SHAP 值 = 特征重要性
    mean_shap = np.abs(shap_values).mean(axis=0)
    
    importance_df = pd.DataFrame({
        'feature': X.columns,
        f'{name}_shap_importance': mean_shap
    })
```

### 9.3 差异比较

```python
def compare_shap_importance(judges_shap_df, fan_shap_df):
    merged = judges_shap_df.merge(fan_shap_df, on='feature')
    
    # 计算差异：正值表示该特征对评委更重要，负值表示对粉丝更重要
    merged['importance_diff'] = merged['judges_shap_importance'] - merged['fan_shap_importance']
```

---

## 十、主要结论与输出文件

### 10.1 关键发现汇总

代码最终输出以下关键发现：

```python
print(f"""
Key Findings Summary:
---------------------
1. Age Effect: 
   - Judges: {age_j:.4f} per year
   - Fans: {age_f:.4f} per year
   - 年龄效应在评委和粉丝中的差异方向

2. Pro Dancer Experience:
   - Judges: {pro_j:.4f} per prior season
   - Fans: {pro_f:.4f} per prior season
   - 专业舞者经验更影响评委还是粉丝

3. Pro Dancer Identity Correlation:
   - Pearson r = {pro_correlation:.3f}
   - 衡量专业舞者对评委和粉丝影响的一致性

4. Performance Model (place_pct):
   - Baseline R² = {r2_baseline:.3f}（人口统计学因素解释的变异）
   - Full R² = {r2_full:.3f}（加入评委和粉丝份额后）

5. Voting Method Impact:
   - 投票方法（百分比 vs 排名）对结果的影响
""")
```

### 10.2 输出文件清单

| 文件名 | 内容描述 |
|--------|----------|
| `task3_ols_results.csv` | OLS 系数比较表（评委 vs 粉丝） |
| `task3_shap_importance.csv` | SHAP 特征重要性比较 |
| `task3_differential_impact.csv` | 关键因素差异影响汇总 |
| `task3_pro_dancer_effects.csv` | 各专业舞者对评委 vs 粉丝的效应 |
| `task3_industry_odds_ratios_judges.csv` | 行业 Odds Ratio（评委模型） |
| `task3_industry_odds_ratios_fan.csv` | 行业 Odds Ratio（粉丝模型） |
| `task3_performance_model.csv` | 表现模型 R² 比较 |
| `task3_ml_model_comparison.csv` | 机器学习模型对比 |
| `task3_ml_feature_importance.csv` | ML 模型特征重要性 |

---

## 十一、回答题目问题

### Q1: How much do such things impact how well a celebrity will do in the competition?

**回答框架：**
1. **表现模型基准 R²（~30%）**：人口统计学特征 + 专业舞者经验能解释约 30% 的最终排名变异
2. **行业 Odds Ratio**：相比 Actor 基准行业，Athlete（运动员）可能有更高/低的优势比
3. **年龄效应**：年龄每增加 1 岁，logit(评委份额) 变化量为 $\beta_{\text{age}}$

### Q2: Do they impact judges scores and fan votes in the same way?

**回答框架：**
1. **系数差异 Z 检验**：输出中列出哪些因素的评委系数与粉丝系数**显著不同**（$p < 0.05$）
2. **专业舞者相关性**：Pearson $r$ 值表明专业舞者身份对评委和粉丝的影响是否一致
   - 若 $r$ 较高（>0.5）：影响方向一致
   - 若 $r$ 较低或为负：评委和粉丝偏好不同类型的专业舞者
3. **SHAP 差异**：哪些特征在评委模型中更重要，哪些在粉丝模型中更重要

---

## 十二、方法论总结

```mermaid
flowchart TD
    A[原始数据] --> B[数据合并与清洗]
    B --> C[特征工程]
    C --> D1[OLS 回归模型]
    C --> D2[机器学习模型]
    
    D1 --> E1[评委模型]
    D1 --> E2[粉丝模型]
    E1 --> F[系数差异<br/>Z检验]
    E2 --> F
    
    D2 --> G1[XGBoost + SHAP]
    D2 --> G2[Random Forest]
    D2 --> G3[Ridge Regression]
    
    F --> H[哪些因素对<br/>评委vs粉丝<br/>影响不同？]
    G1 --> I[特征重要性<br/>差异分析]
    
    H --> J[最终结论]
    I --> J
```

**核心创新点：**
1. **双模型比较**：同时建模评委和粉丝，直接比较系数
2. **Logit 变换**：适应比例数据的特性
3. **多层次验证**：OLS 提供可解释系数，ML 模型验证稳健性，SHAP 提供非线性解释
4. **专业舞者相关性分析**：直接回答"影响是否相同"的核心问题
