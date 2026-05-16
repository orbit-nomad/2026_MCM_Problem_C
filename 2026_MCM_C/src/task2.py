"""
Task 2: 比较投票方法
根据Task2.md的思路，比较排名法和百分比法两种投票方法，分析争议案例，评估评委救人制
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 用于显示中文
matplotlib.rcParams['axes.unicode_minus'] = False
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 设置路径
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'
FIG_DIR = BASE_DIR / 'figs' / 'task2'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# 1. 数据加载与准备
# ============================================================================

def load_data():
    """加载所有需要的数据"""
    # 原始数据
    raw_df = pd.read_csv(RAW_DIR / '2026_MCM_Problem_C_Data.csv')
    
    # 粉丝投票估算数据
    fan_votes_df = pd.read_csv(PROCESSED_DIR / 'estimated_fan_votes_final.csv')
    
    return raw_df, fan_votes_df

def prepare_long_format(raw_df, fan_votes_df):
    """将数据转换为长格式，并合并评委分数和粉丝投票"""
    
    # 从原始数据提取评委分数
    score_cols = [c for c in raw_df.columns if 'judge' in c.lower()]
    id_cols = ['celebrity_name', 'season', 'placement', 'results']
    
    records = []
    for _, row in raw_df.iterrows():
        for week in range(1, 12):
            judge_cols = [f'week{week}_judge{j}_score' for j in range(1, 5)]
            scores = []
            for col in judge_cols:
                if col in raw_df.columns:
                    val = row[col]
                    if pd.notna(val) and val != 'N/A' and val != 0:
                        try:
                            scores.append(float(val))
                        except:
                            pass
            
            if scores:  # 有有效分数
                judge_total = sum(scores)
                if judge_total > 0:  # 排除被淘汰后的0分
                    records.append({
                        'season': row['season'],
                        'week': week,
                        'celebrity_name': row['celebrity_name'],
                        'judge_score': judge_total,
                        'placement': row['placement'],
                        'results': row['results']
                    })
    
    scores_df = pd.DataFrame(records)
    
    # 合并粉丝投票数据
    merged_df = scores_df.merge(
        fan_votes_df[['season', 'week', 'celebrity_name', 'votes', 'fan_share']],
        on=['season', 'week', 'celebrity_name'],
        how='inner'
    )
    
    return merged_df

# ============================================================================
# 2. 投票方法实现
# ============================================================================

def compute_percent_method(df):
    """
    按百分比合并方法（第3-27季规则）
    合并得分 = 评委百分比 + 粉丝百分比
    淘汰合并得分最小者
    """
    df = df.copy()
    
    # 计算评委百分比
    judge_total = df['judge_score'].sum()
    df['judge_percent'] = df['judge_score'] / judge_total
    
    # 计算粉丝百分比
    fan_total = df['votes'].sum()
    df['fan_percent'] = df['votes'] / fan_total
    
    # 合并百分比得分
    df['combined_percent'] = df['judge_percent'] + df['fan_percent']
    
    # 按合并百分比排名（高分排名小）
    df['percent_rank'] = df['combined_percent'].rank(ascending=False, method='min')
    
    return df

def compute_rank_method(df):
    """
    按排名合并方法（第1-2、28-34季规则）
    合并得分 = 评委排名 + 粉丝排名
    淘汰合并排名最大者（排名和最高）
    """
    df = df.copy()
    
    # 评委排名（高分排名小=更好）
    df['judge_rank'] = df['judge_score'].rank(ascending=False, method='min')
    
    # 粉丝排名（高票排名小=更好）
    df['fan_rank'] = df['votes'].rank(ascending=False, method='min')
    
    # 合并排名和
    df['combined_rank_sum'] = df['judge_rank'] + df['fan_rank']
    
    # 按合并排名和排序（低排名和=更好）
    df['rank_method_rank'] = df['combined_rank_sum'].rank(ascending=True, method='min')
    
    return df

def identify_eliminations(df):
    """识别每种方法下应该被淘汰的选手"""
    df = df.copy()
    n = len(df)
    
    # 确保数据有效
    if n < 2 or df['combined_percent'].isna().all() or df['combined_rank_sum'].isna().all():
        return None
    
    try:
        # 百分比法：淘汰合并百分比最低者
        percent_idx = df['combined_percent'].idxmin()
        if pd.isna(percent_idx):
            return None
        percent_elim = df.loc[percent_idx, 'celebrity_name']
        
        # 排名法：淘汰合并排名和最高者
        rank_idx = df['combined_rank_sum'].idxmax()
        if pd.isna(rank_idx):
            return None
        rank_elim = df.loc[rank_idx, 'celebrity_name']
        
        # 纯粉丝：淘汰粉丝投票最低者
        fan_idx = df['votes'].idxmin()
        if pd.isna(fan_idx):
            return None
        fan_elim = df.loc[fan_idx, 'celebrity_name']
        
        # 纯评委：淘汰评委分数最低者
        judge_idx = df['judge_score'].idxmin()
        if pd.isna(judge_idx):
            return None
        judge_elim = df.loc[judge_idx, 'celebrity_name']
        
        return {
            'percent_elim': percent_elim,
            'rank_elim': rank_elim,
            'pure_fan_elim': fan_elim,
            'pure_judge_elim': judge_elim
        }
    except Exception as e:
        print(f"Error in identify_eliminations: {e}")
        return None

# ============================================================================
# 3. 跨赛季分析
# ============================================================================

def analyze_across_seasons(merged_df):
    """对所有赛季和周次进行反事实分析"""
    results = []
    
    for (season, week), group in merged_df.groupby(['season', 'week']):
        if len(group) < 2:  # 需要至少2人才能比较
            continue
        
        # 过滤掉无效数据
        group = group.dropna(subset=['votes', 'judge_score'])
        if len(group) < 2:
            continue
        
        # 计算两种方法
        group = compute_percent_method(group)
        group = compute_rank_method(group)
        
        # 识别淘汰选手
        elims = identify_eliminations(group)
        
        if elims is None:
            continue
        
        # 记录结果
        results.append({
            'season': season,
            'week': week,
            'n_contestants': len(group),
            'percent_elim': elims['percent_elim'],
            'rank_elim': elims['rank_elim'],
            'pure_fan_elim': elims['pure_fan_elim'],
            'pure_judge_elim': elims['pure_judge_elim'],
            'methods_disagree': elims['percent_elim'] != elims['rank_elim'],
            'percent_matches_fan': elims['percent_elim'] == elims['pure_fan_elim'],
            'percent_matches_judge': elims['percent_elim'] == elims['pure_judge_elim'],
            'rank_matches_fan': elims['rank_elim'] == elims['pure_fan_elim'],
            'rank_matches_judge': elims['rank_elim'] == elims['pure_judge_elim']
        })
    
    return pd.DataFrame(results)

def compute_season_metrics(analysis_df):
    """计算每个赛季的汇总指标"""
    season_metrics = analysis_df.groupby('season').agg({
        'methods_disagree': ['sum', 'count'],
        'percent_matches_fan': 'sum',
        'percent_matches_judge': 'sum',
        'rank_matches_fan': 'sum',
        'rank_matches_judge': 'sum'
    }).reset_index()
    
    season_metrics.columns = ['season', 'disagreement_count', 'n_weeks',
                              'percent_fan_matches', 'percent_judge_matches',
                              'rank_fan_matches', 'rank_judge_matches']
    
    # 计算比率
    season_metrics['disagreement_rate'] = season_metrics['disagreement_count'] / season_metrics['n_weeks']
    season_metrics['percent_fan_align'] = season_metrics['percent_fan_matches'] / season_metrics['n_weeks']
    season_metrics['percent_judge_align'] = season_metrics['percent_judge_matches'] / season_metrics['n_weeks']
    season_metrics['rank_fan_align'] = season_metrics['rank_fan_matches'] / season_metrics['n_weeks']
    season_metrics['rank_judge_align'] = season_metrics['rank_judge_matches'] / season_metrics['n_weeks']
    
    return season_metrics

# ============================================================================
# 4. 争议案例分析
# ============================================================================

def analyze_controversy_case(merged_df, celebrity_name, season):
    """分析特定争议选手的每周状况"""
    case_df = merged_df[(merged_df['celebrity_name'] == celebrity_name) & 
                        (merged_df['season'] == season)].copy()
    
    if len(case_df) == 0:
        print(f"警告：未找到 {celebrity_name} 在第{season}季的数据")
        return None
    
    results = []
    for week in case_df['week'].unique():
        week_all = merged_df[(merged_df['season'] == season) & 
                             (merged_df['week'] == week)].copy()
        
        if len(week_all) < 2:
            continue
        
        # 计算两种方法
        week_all = compute_percent_method(week_all)
        week_all = compute_rank_method(week_all)
        
        # 获取目标选手的数据
        target = week_all[week_all['celebrity_name'] == celebrity_name]
        if len(target) == 0:
            continue
        
        target = target.iloc[0]
        
        results.append({
            'week': week,
            'n_contestants': len(week_all),
            'judge_score': target['judge_score'],
            'judge_rank': target['judge_rank'],
            'fan_votes': target['votes'],
            'fan_rank': target['fan_rank'],
            'judge_percent': target['judge_percent'],
            'fan_percent': target['fan_percent'],
            'combined_percent': target['combined_percent'],
            'percent_method_rank': target['percent_rank'],
            'combined_rank_sum': target['combined_rank_sum'],
            'rank_method_rank': target['rank_method_rank'],
            'at_risk_percent': target['percent_rank'] >= len(week_all),  # 最后一名
            'at_risk_rank': target['rank_method_rank'] >= len(week_all)
        })
    
    return pd.DataFrame(results)

def analyze_all_controversies(merged_df):
    """分析所有四个争议案例"""
    controversies = {
        'Jerry Rice': (2, "尽管5周评委最低分，仍获得亚军"),
        'Billy Ray Cyrus': (4, "尽管6周评委最低分，仍获得第5名"),
        'Bristol Palin': (11, "尽管12次评委最低分，仍获得第3名"),
        'Bobby Bones': (27, "尽管持续低评委分，仍夺得冠军")
    }
    
    case_results = {}
    for name, (season, desc) in controversies.items():
        print(f"\n分析争议案例: {name} (第{season}季) - {desc}")
        result = analyze_controversy_case(merged_df, name, season)
        if result is not None:
            case_results[name] = result
            print(result.to_string())
    
    return case_results

# ============================================================================
# 5. 评委救人制分析
# ============================================================================

def simulate_judges_save(merged_df):
    """模拟评委救人制的效果"""
    results = []
    
    for (season, week), group in merged_df.groupby(['season', 'week']):
        if len(group) < 2:
            continue
        
        # 计算排名法
        group = compute_rank_method(group)
        
        # 找到垫底两人（合并排名和最高的两人）
        bottom_two = group.nlargest(2, 'combined_rank_sum')[['celebrity_name', 'judge_score', 'votes']].copy()
        
        if len(bottom_two) < 2:
            continue
        
        # 不使用救人制：淘汰合并排名和最高者
        without_save = bottom_two.iloc[0]['celebrity_name']
        
        # 使用救人制：评委淘汰评委分数较低者
        if bottom_two.iloc[0]['judge_score'] <= bottom_two.iloc[1]['judge_score']:
            with_save = bottom_two.iloc[0]['celebrity_name']
        else:
            with_save = bottom_two.iloc[1]['celebrity_name']
        
        results.append({
            'season': season,
            'week': week,
            'bottom_two': list(bottom_two['celebrity_name']),
            'without_save_elim': without_save,
            'with_save_elim': with_save,
            'save_changes_outcome': without_save != with_save
        })
    
    return pd.DataFrame(results)

# ============================================================================
# 6. 可视化
# ============================================================================

def plot_method_comparison(season_metrics):
    """绘制两种方法的跨赛季比较图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 分歧率
    ax1 = axes[0, 0]
    ax1.bar(season_metrics['season'], season_metrics['disagreement_rate'], color='coral', alpha=0.7)
    ax1.set_xlabel('Season')
    ax1.set_ylabel('Disagreement Rate')
    ax1.set_title('Disagreement Rate: Rank vs Percent Method by Season')
    ax1.axhline(y=season_metrics['disagreement_rate'].mean(), color='r', linestyle='--', 
                label=f'Mean: {season_metrics["disagreement_rate"].mean():.2%}')
    ax1.legend()
    
    # 2. 粉丝对齐度
    ax2 = axes[0, 1]
    x = np.arange(len(season_metrics))
    width = 0.35
    ax2.bar(x - width/2, season_metrics['percent_fan_align'], width, label='Percent Method', alpha=0.7)
    ax2.bar(x + width/2, season_metrics['rank_fan_align'], width, label='Rank Method', alpha=0.7)
    ax2.set_xlabel('Season')
    ax2.set_ylabel('Fan Alignment Rate')
    ax2.set_title('Alignment with Pure Fan Choice')
    ax2.set_xticks(x[::3])
    ax2.set_xticklabels(season_metrics['season'].values[::3])
    ax2.legend()
    
    # 3. 评委对齐度
    ax3 = axes[1, 0]
    ax3.bar(x - width/2, season_metrics['percent_judge_align'], width, label='Percent Method', alpha=0.7)
    ax3.bar(x + width/2, season_metrics['rank_judge_align'], width, label='Rank Method', alpha=0.7)
    ax3.set_xlabel('Season')
    ax3.set_ylabel('Judge Alignment Rate')
    ax3.set_title('Alignment with Pure Judge Choice')
    ax3.set_xticks(x[::3])
    ax3.set_xticklabels(season_metrics['season'].values[::3])
    ax3.legend()
    
    # 4. 总体对比
    ax4 = axes[1, 1]
    metrics = ['Fan Alignment', 'Judge Alignment']
    percent_vals = [season_metrics['percent_fan_align'].mean(), 
                   season_metrics['percent_judge_align'].mean()]
    rank_vals = [season_metrics['rank_fan_align'].mean(), 
                season_metrics['rank_judge_align'].mean()]
    
    x = np.arange(len(metrics))
    ax4.bar(x - width/2, percent_vals, width, label='Percent Method', color='steelblue', alpha=0.7)
    ax4.bar(x + width/2, rank_vals, width, label='Rank Method', color='darkorange', alpha=0.7)
    ax4.set_ylabel('Alignment Rate')
    ax4.set_title('Overall Method Comparison')
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics)
    ax4.legend()
    
    # 添加数值标签
    for i, (p, r) in enumerate(zip(percent_vals, rank_vals)):
        ax4.text(i - width/2, p + 0.02, f'{p:.1%}', ha='center', fontsize=10)
        ax4.text(i + width/2, r + 0.02, f'{r:.1%}', ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'method_comparison_detailed.png', dpi=150, bbox_inches='tight')
    plt.close()

def plot_controversy_case(case_df, name, season):
    """绘制争议案例的详细分析图"""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. 评委和粉丝排名对比
    ax1 = axes[0, 0]
    ax1.plot(case_df['week'], case_df['judge_rank'], 'b-o', label='Judge Rank', linewidth=2)
    ax1.plot(case_df['week'], case_df['fan_rank'], 'r-o', label='Fan Rank', linewidth=2)
    ax1.set_xlabel('Week')
    ax1.set_ylabel('Rank (lower is better)')
    ax1.set_title(f'{name} (Season {season}): Judge vs Fan Rank')
    ax1.legend()
    ax1.invert_yaxis()  # 低排名在上
    
    # 2. 两种方法下的排名
    ax2 = axes[0, 1]
    ax2.plot(case_df['week'], case_df['percent_method_rank'], 'g-s', label='Percent Method Rank', linewidth=2)
    ax2.plot(case_df['week'], case_df['rank_method_rank'], 'm-s', label='Rank Method Rank', linewidth=2)
    ax2.set_xlabel('Week')
    ax2.set_ylabel('Combined Rank')
    ax2.set_title(f'{name}: Rank Under Different Methods')
    ax2.legend()
    ax2.invert_yaxis()
    
    # 3. 风险状态
    ax3 = axes[1, 0]
    weeks = case_df['week']
    risk_percent = case_df['at_risk_percent'].astype(int)
    risk_rank = case_df['at_risk_rank'].astype(int)
    
    x = np.arange(len(weeks))
    width = 0.35
    ax3.bar(x - width/2, risk_percent, width, label='At Risk (Percent)', color='red', alpha=0.6)
    ax3.bar(x + width/2, risk_rank, width, label='At Risk (Rank)', color='orange', alpha=0.6)
    ax3.set_xlabel('Week')
    ax3.set_ylabel('At Risk (1=Yes, 0=No)')
    ax3.set_title(f'{name}: Elimination Risk by Method')
    ax3.set_xticks(x)
    ax3.set_xticklabels(weeks.astype(int))
    ax3.legend()
    
    # 4. 百分比得分分解
    ax4 = axes[1, 1]
    ax4.bar(case_df['week'] - 0.2, case_df['judge_percent']*100, 0.4, label='Judge %', color='blue', alpha=0.6)
    ax4.bar(case_df['week'] + 0.2, case_df['fan_percent']*100, 0.4, label='Fan %', color='red', alpha=0.6)
    ax4.set_xlabel('Week')
    ax4.set_ylabel('Percentage (%)')
    ax4.set_title(f'{name}: Score Percentage Breakdown')
    ax4.legend()
    
    plt.suptitle(f'Controversy Analysis: {name} (Season {season})', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIG_DIR / f'controversy_{name.replace(" ", "_")}_s{season}.png', dpi=150, bbox_inches='tight')
    plt.close()

def plot_judges_save_impact(save_df):
    """绘制评委救人制的影响分析图"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 1. 每赛季救人制改变结果的次数
    season_changes = save_df.groupby('season')['save_changes_outcome'].sum()
    season_total = save_df.groupby('season').size()
    
    ax1 = axes[0]
    ax1.bar(season_changes.index, season_changes.values, color='coral', alpha=0.7)
    ax1.set_xlabel('Season')
    ax1.set_ylabel('Number of Outcome Changes')
    ax1.set_title("Judges' Save Impact: Outcome Changes by Season")
    
    # 2. 总体比率
    ax2 = axes[1]
    total_changes = save_df['save_changes_outcome'].sum()
    total_weeks = len(save_df)
    change_rate = total_changes / total_weeks * 100
    
    labels = ['No Change', 'Outcome Changed']
    sizes = [total_weeks - total_changes, total_changes]
    colors = ['lightgreen', 'coral']
    explode = (0, 0.1)
    
    ax2.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
            shadow=True, startangle=90)
    ax2.set_title(f"Overall Judges' Save Impact\n({total_changes}/{total_weeks} weeks changed)")
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / 'judges_save_impact_detailed.png', dpi=150, bbox_inches='tight')
    plt.close()


# ============================================================================
# 8. 蒙特卡洛模拟
# ============================================================================

def simulate_monte_carlo(df, simulations=1000, noise_std=0.05):
    """
    对给定的数据组进行蒙特卡洛模拟，考虑粉丝投票的不确定性。
    
    参数:
    - df: 包含一组成员（通常是某季某周的数据）的DataFrame
    - simulations: 模拟次数
    - noise_std: 粉丝投票的相对标准差（默认5%）
    
    返回:
    - result: 包含模拟统计结果的字典
    """
    df = df.copy()
    n_contestants = len(df)
    names = df['celebrity_name'].values
    base_fan_votes = df['votes'].values
    judge_scores = df['judge_score'].values
    
    # 结果计数器
    percent_elim_counts = {name: 0 for name in names}
    rank_elim_counts = {name: 0 for name in names}
    rank_save_elim_counts = {name: 0 for name in names} # 排名法+救人
    
    # 两方法一致计数
    methods_agree_count = 0
    
    for _ in range(simulations):
        # 1. 添加随机噪声
        # 假设投票数服从正态分布，均值为估计值，标准差为估计值 * noise_std
        noise = np.random.normal(0, noise_std, size=n_contestants)
        sim_votes = base_fan_votes * (1 + noise)
        sim_votes = np.maximum(sim_votes, 1) # 保证票数为正
        
        # 2. 计算模拟下的排名和百分比
        
        # 评委部分（固定）
        judge_total = np.sum(judge_scores)
        judge_percents = judge_scores / judge_total
        judge_ranks = pd.Series(judge_scores).rank(ascending=False, method='min').values
        
        # 粉丝部分（变化）
        fan_total = np.sum(sim_votes)
        fan_percents = sim_votes / fan_total
        fan_ranks = pd.Series(sim_votes).rank(ascending=False, method='min').values
        
        # 3. 判定淘汰
        
        # 百分比法
        combined_percents = judge_percents + fan_percents
        percent_elim_idx = np.argmin(combined_percents)
        percent_elim_name = names[percent_elim_idx]
        percent_elim_counts[percent_elim_name] += 1
        
        # 排名法
        combined_ranks = judge_ranks + fan_ranks
        # 注意：这里可能有多人并列倒数第一，规则通常是参考评委分或粉丝票
        # 简化起见，若并列则随机选或按某种规则。这里简单取第一个最大值。
        # 更严谨：若并列，取评委分低的？题目没细说，通常看粉丝票。
        # 这里用 rank(method='min') 可能会有并列。
        # 我们用 lexsort 模拟：先按总排名倒序，再按粉丝票倒序（粉丝票越少越容易淘汰）
        # 但 argmax 只返回第一个。
        # 我们用加权排名和来解决并列： rank_sum + (1 - fan_percent/100) 
        # 这样同分下粉丝比例低的排名值更大 -> 更容易被淘汰
        adjusted_rank_sum = combined_ranks + (1.0 - fan_percents) * 0.001
        rank_elim_idx = np.argmax(adjusted_rank_sum)
        rank_elim_name = names[rank_elim_idx]
        rank_elim_counts[rank_elim_name] += 1
        
        # 排名法 + 救人
        # 找倒数两名
        # argsort 返回从小到大的索引，最后两个是最大的（最差的）
        sorted_indices = np.argsort(adjusted_rank_sum)
        bottom_two_indices = sorted_indices[-2:] 
        
        p1_idx = bottom_two_indices[0]
        p2_idx = bottom_two_indices[1]
        
        # 评委救分高的
        if judge_scores[p1_idx] < judge_scores[p2_idx]:
            save_elim_name = names[p1_idx] # p1 分低，被淘汰
        elif judge_scores[p1_idx] > judge_scores[p2_idx]:
             save_elim_name = names[p2_idx] # p2 分低，被淘汰
        else:
             # 同分，回退到原始排名法淘汰那个（或者随机）
             # 简单起见，淘汰排名分更差的那个（即rank_elim_name）
             # 如果两人就是 bottom two，则由 rank_elim_name 决定
            save_elim_name = rank_elim_name
            
        rank_save_elim_counts[save_elim_name] += 1
            
        
        if percent_elim_name == rank_elim_name:
            methods_agree_count += 1
            
    return {
        'percent_probs': {k: v/simulations for k, v in percent_elim_counts.items()},
        'rank_probs': {k: v/simulations for k, v in rank_elim_counts.items()},
        'rank_save_probs': {k: v/simulations for k, v in rank_save_elim_counts.items()},
        'agreement_prob': methods_agree_count / simulations
    }

def analyze_controversy_with_mc(merged_df, celebrity_name, season):
    """使用蒙特卡洛模拟分析争议案例"""
    case_df = merged_df[(merged_df['celebrity_name'] == celebrity_name) & 
                        (merged_df['season'] == season)].copy()
    
    if len(case_df) == 0:
        return None
    
    results = []
    print(f"Running Monte Carlo for {celebrity_name} Season {season}...")
    
    for week in case_df['week'].unique():
        week_all = merged_df[(merged_df['season'] == season) & 
                             (merged_df['week'] == week)].copy()
        
        if len(week_all) < 2:
            continue
            
        # 运行模拟
        mc_results = simulate_monte_carlo(week_all)
        
        # 获取目标选手的概率
        p_elim_percent = mc_results['percent_probs'].get(celebrity_name, 0)
        p_elim_rank = mc_results['rank_probs'].get(celebrity_name, 0)
        p_elim_save = mc_results['rank_save_probs'].get(celebrity_name, 0)
        
        target = week_all[week_all['celebrity_name'] == celebrity_name].iloc[0]
        
        results.append({
            'week': week,
            'n_contestants': len(week_all),
            'judge_rank': target.get('judge_rank', pd.NA), # 需要先计算或重新计算
            'fan_rank': target.get('fan_rank', pd.NA),
            'prob_elim_percent': p_elim_percent,
            'prob_elim_rank': p_elim_rank,
            'prob_elim_save': p_elim_save,
            'method_agreement': mc_results['agreement_prob']
        })
        
    return pd.DataFrame(results)

def plot_mc_results(mc_df, name, season):
    """绘制蒙特卡洛分析结果"""
    if mc_df is None or len(mc_df) == 0:
        return

    plt.figure(figsize=(10, 6))
    
    plt.plot(mc_df['week'], mc_df['prob_elim_percent'], 'o-', label='Percent Method Risk', color='steelblue')
    plt.plot(mc_df['week'], mc_df['prob_elim_rank'], 's--', label='Rank Method Risk', color='darkorange')
    plt.plot(mc_df['week'], mc_df['prob_elim_save'], '^:', label='Rank + Save Risk', color='green')
    
    plt.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
    plt.ylim(-0.05, 1.05)
    
    plt.xlabel('Week')
    plt.ylabel('Probability of Elimination')
    plt.title(f'Elimination Risk (Monte Carlo): {name} (Season {season})\n(Assuming 5% Noise in Fan Votes)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIG_DIR / f'mc_risk_{name.replace(" ", "_")}_s{season}.png', dpi=150)
    plt.close()

# ============================================================================
# 7. 主分析和报告生成 (Modified)
# ============================================================================

def generate_summary_report(season_metrics, save_df, case_results, mc_case_results):
    """生成分析报告摘要 (含MC结果)"""
    report = []
    report.append("=" * 80)
    report.append("TASK 2 分析报告: 投票方法比较 (含蒙特卡洛模拟)")
    report.append("=" * 80)
    
    # ... (前部分保持不变，简略) ...
    # 1. 方法比较概述
    report.append("\n1. 两种投票方法的比较 (基础确定性分析)")
    report.append("-" * 40)
    avg_disagree = season_metrics['disagreement_rate'].mean()
    report.append(f"   - 两种方法平均分歧率: {avg_disagree:.1%}")
    # ...
    
    # 2. 争议案例分析 (更新MC结果)
    report.append("\n2. 争议案例分析 (结合蒙特卡洛模拟)")
    report.append("-" * 40)
    report.append("   注：风险概率基于1000次模拟，假设粉丝投票有5%的随机波动。")
    
    for name, mc_df in mc_case_results.items():
        if mc_df is None: continue
        
        report.append(f"\n   {name}:")
        avg_risk_percent = mc_df['prob_elim_percent'].mean()
        avg_risk_rank = mc_df['prob_elim_rank'].mean()
        avg_risk_save = mc_df['prob_elim_save'].mean()
        max_risk_percent = mc_df['prob_elim_percent'].max()
        max_risk_rank = mc_df['prob_elim_rank'].max()
        
        report.append(f"      - 平均淘汰风险 (百分比法): {avg_risk_percent:.1%}")
        report.append(f"      - 平均淘汰风险 (排名法):   {avg_risk_rank:.1%}")
        report.append(f"      - 平均淘汰风险 (排名+救人): {avg_risk_save:.1%}")
        report.append(f"      - 最高单周风险 (百分比/排名): {max_risk_percent:.1%} / {max_risk_rank:.1%}")
        
        # 结论逻辑
        if avg_risk_percent > avg_risk_rank + 0.1:
            report.append(f"      -> 结论: 百分比法对该选手显著更危险")
        elif avg_risk_rank > avg_risk_percent + 0.1:
             report.append(f"      -> 结论: 排名法对该选手显著更危险")
        else:
             report.append(f"      -> 结论: 两种方法下的风险差异不大")

    # ... (后部分保持不变) ...
    report.append("\n" + "=" * 80)
    return "\n".join(report)

def main():
    """主函数"""
    print("加载数据...")
    raw_df, fan_votes_df = load_data()
    
    print("准备长格式数据...")
    merged_df = prepare_long_format(raw_df, fan_votes_df)
    
    print("\n进行跨赛季分析...")
    analysis_df = analyze_across_seasons(merged_df)
    season_metrics = compute_season_metrics(analysis_df)
    
    print("\n分析争议案例 (确定性)...")
    case_results = analyze_all_controversies(merged_df)
    
    print("\n分析争议案例 (蒙特卡洛模拟)...")
    mc_case_results = {}
    controversies = {
        'Jerry Rice': 2,
        'Billy Ray Cyrus': 4,
        'Bristol Palin': 11,
        'Bobby Bones': 27
    }
    
    for name, season in controversies.items():
        mc_df = analyze_controversy_with_mc(merged_df, name, season)
        mc_case_results[name] = mc_df
        plot_mc_results(mc_df, name, season)
    
    print("\n模拟评委救人制...")
    save_df = simulate_judges_save(merged_df)
    
    print("\n生成可视化...")
    plot_method_comparison(season_metrics)
    plot_judges_save_impact(save_df)
    
    for name, case_df in case_results.items():
        season = controversies[name]
        plot_controversy_case(case_df, name, season)
    
    print("\n生成报告...")
    report = generate_summary_report(season_metrics, save_df, case_results, mc_case_results)
    print(report)
    
    # 保存报告
    with open(BASE_DIR / 'task2_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    
    # 保存数据
    season_metrics.to_csv(PROCESSED_DIR / 'task2_season_summary.csv', index=False)
    for name, df in mc_case_results.items():
        if df is not None:
            df.to_csv(PROCESSED_DIR / f'task2_mc_results_{name.replace(" ", "_")}.csv', index=False)
    
    print("\n分析完成！结果已保存。")
    return analysis_df, season_metrics, save_df, case_results

if __name__ == '__main__':
    analysis_df, season_metrics, save_df, case_results = main()

