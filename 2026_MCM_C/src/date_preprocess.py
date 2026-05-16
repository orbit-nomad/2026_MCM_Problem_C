"""
2026 MCM Problem C — Task 1: 数据预处理

输入（从 data/raw/ 读取）:
  - 2026_MCM_Problem_C_Data.csv：题目原始数据
  - dwts_bottom_two_s28_s32.csv：赛季28-32每周bottom two组合
  - dwts_episode_ratings_wikipedia.csv：收视率（用于总票数标定；也兼容 dwts_ratings.csv / viewers_millions.csv）

输出(写到 data/processed/ 目录):
  - contestants_long.csv：长格式选手得分数据
  - contestants_features.csv：选手衍生特征数据
  - ratings_clean.csv：清洗后收视率数据
  - bottom_two_parsed.csv：解析后的 bottom two 数据
  - merged_data.csv：整合后完整数据集
  - contestants_info.csv：选手静态信息表
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# Logging (avoid non-GBK symbols on Windows consoles)
# ============================================================
def log(msg: str) -> None:
    print(msg)

# ============================================================
# 路径配置
# ============================================================
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 名称规范化（修正已知错误/别名）
# ============================================================
NAME_NORMALIZATION = {
    'Ashley Hamiliton': 'Ashley Hamilton',  # 原始数据拼写错误
    'Sherri Sheperd': 'Sherri Shepherd',    # 原始数据拼写错误
    'Veron Davis': 'Vernon Davis',          # 原始数据拼写错误
    'Mike "The Miz" Mizanin': 'The Miz'     # 统一使用艺名
}

# ============================================================
# air_date 手动锚点（用于整季缺失时推断）
# 填写方式：season -> {"week": 周次, "air_date": "YYYY-MM-DD"}
# 例如：11: {"week": 1, "air_date": "2010-09-20"}
# ============================================================
AIR_DATE_ANCHORS = {
    11: {"week": 1, "air_date": "2010-09-20"},
    12: {"week": 1, "air_date": "2011-03-21"},
    31: {"week": 1, "air_date": "2022-09-19"},
}

def normalize_celebrity_names(df, column='celebrity_name'):
    """统一选手姓名，确保跨数据源可合并"""
    if column in df.columns:
        df[column] = df[column].replace(NAME_NORMALIZATION)
    return df

def fill_empty_as_missing(df):
    """将空字符串/纯空白统一替换为缺失值"""
    obj_cols = df.select_dtypes(include=['object']).columns
    if len(obj_cols) > 0:
        df[obj_cols] = df[obj_cols].replace(r'^\s*$', np.nan, regex=True)
    return df

def fill_missing_air_dates_from_anchor(df, anchors=AIR_DATE_ANCHORS):
    """
    用单个锚点日期推断整季 air_date（假设每周固定+7天）。
    仅用于该季 air_date 缺失的情况。
    """
    if not anchors:
        return df
    df = df.copy()
    df['air_date'] = pd.to_datetime(df['air_date'], errors='coerce')
    for season, info in anchors.items():
        if season not in df['season'].values:
            continue
        week = int(info.get("week", 0) or 0)
        anchor = pd.to_datetime(info.get("air_date"), errors='coerce')
        if week <= 0 or pd.isna(anchor):
            continue
        base = anchor - pd.Timedelta(days=7 * (week - 1))
        mask = (df['season'] == season) & df['air_date'].isna()
        if mask.any():
            df.loc[mask, 'air_date'] = df.loc[mask, 'week'].astype(int).map(
                lambda w: base + pd.Timedelta(days=7 * (w - 1))
            )
    return df

# ============================================================
# 1. 数据加载
# ============================================================
def load_raw_data():
    """加载所有原始数据文件"""
    data = {}
    
    # 主数据集
    data['main'] = pd.read_csv(
        RAW_DIR / "2026_MCM_Problem_C_Data.csv",
        na_values=['N/A', 'n/a', '']
    )
    # 修正已知姓名错误/别名，保证与其他数据源一致
    data['main'] = normalize_celebrity_names(data['main'])
    
    # Bottom two 数据
    data['bottom_two'] = pd.read_csv(RAW_DIR / "dwts_bottom_two_s28_s32.csv")
    
    # 收视率数据（多来源兼容）
    ratings_candidates = [
        RAW_DIR / "dwts_episode_ratings_wikipedia.csv",
        RAW_DIR / "viewers_millions.csv",
        RAW_DIR / "dwts_ratings.csv",
    ]
    ratings_path = next((p for p in ratings_candidates if p.exists()), None)
    if ratings_path is None:
        raise FileNotFoundError(
            "ratings file not found (expected one of dwts_episode_ratings_wikipedia.csv / dwts_ratings.csv / viewers_millions.csv)"
        )
    if ratings_path.name != "dwts_episode_ratings_wikipedia.csv":
        log(f"! 未找到 dwts_episode_ratings_wikipedia.csv，改用 {ratings_path.name}")
    data['ratings'] = pd.read_csv(ratings_path)

    log("[OK] 原始数据加载完成")
    for name, df in data.items():
        log(f"  - {name}: {df.shape[0]} 行, {df.shape[1]} 列")
    
    return data

# ============================================================
# 2. 主数据集处理：宽表转长表
# ============================================================
def reshape_main_data(df_main):
    """
    将主数据集从宽格式转换为长格式
    处理淘汰后的0分 -> NaN
    """
    # 提取基本信息列
    info_cols = [
        'celebrity_name', 'ballroom_partner', 'celebrity_industry',
        'celebrity_homestate', 'celebrity_homecountry/region',
        'celebrity_age_during_season', 'season', 'results', 'placement'
    ]
    
    # 处理homestate缺失：非美国选手标记为 'Non-US'
    df_main['celebrity_homestate'] = df_main['celebrity_homestate'].fillna('Non-US')
    
    # 提取得分列并解析（weekX_judgeY_score）
    score_cols = [c for c in df_main.columns if c.startswith('week') and '_judge' in c and c.endswith('_score')]
    
    # 创建长格式数据
    records = []
    for _, row in df_main.iterrows():
        celebrity = row['celebrity_name']
        season = row['season']
        placement = row['placement']
        
        # 解析 results 获取淘汰周
        results = str(row['results'])
        if 'Eliminated Week' in results:
            eliminated_week = int(results.replace('Eliminated Week ', '').strip())
        elif results == '1st Place':
            eliminated_week = 99  # 冠军，未淘汰
        elif 'Withdrew' in results:
            # 退赛：用最后一次有得分的周作为淘汰周
            last_active_week = 0
            for col in score_cols:
                week = int(col.split('_')[0].replace('week', ''))
                val = row[col]
                if pd.notna(val) and val > 0:
                    last_active_week = max(last_active_week, week)
            eliminated_week = last_active_week
        else:
            eliminated_week = 99
        
        for col in score_cols:
            # 解析列名: weekX_judgeY_score
            parts = col.split('_')
            week = int(parts[0].replace('week', ''))
            judge = int(parts[1].replace('judge', ''))
            score = row[col]

            # 0 分通常表示缺失（实际评分不应为 0）
            if pd.notna(score) and score == 0:
                score = np.nan

            # 淘汰后的0分转为NaN
            if week > eliminated_week and (pd.isna(score) or score == 0):
                score = np.nan
            
            records.append({
                'season': season,
                'celebrity_name': celebrity,
                'week': week,
                'judge': judge,
                'score': score,
                'placement': placement,
                'eliminated_week': eliminated_week
            })
    
    df_long = pd.DataFrame(records)
    
    # 保留基本信息表
    df_info = df_main[info_cols].copy()
    
    log(f"[OK] 主数据集转换完成: {df_long.shape[0]} 条得分记录")
    return df_long, df_info

# ============================================================
# 3. 收视率缺失值插值
# ============================================================
def impute_ratings(df_ratings):
    """
    清洗收视率数据（仅保留 viewers_millions）
    """
    df = df_ratings.copy()

    # 不需要的列先移除
    df = df.drop(columns=['episode', 'title', 'wiki_url'], errors='ignore')

    # 去掉不再使用的字段
    df = df.drop(columns=['rating_18_49', 'share_18_49'], errors='ignore')

    # 清理旧的派生列（避免重复/覆盖带来混淆）
    df = df.drop(columns=[c for c in df.columns if str(c).endswith(('_zscore', '_minmax'))], errors='ignore')
    
    # 确保数值类型
    df['viewers_millions'] = pd.to_numeric(df['viewers_millions'], errors='coerce')
    
    # 统一日期格式
    df['air_date'] = pd.to_datetime(df['air_date'], errors='coerce')
    # 若整季缺失，可用锚点推断
    df = fill_missing_air_dates_from_anchor(df)
    
    log("[OK] 收视率数据处理完成")
    return df

# ============================================================
# 3b. 收视率缺失赛季插值
# ============================================================
def _resample_series(values, n_target):
    """将序列按季内相对位置重采样到目标长度"""
    if len(values) == 0:
        return np.full(n_target, np.nan)
    if len(values) == 1:
        return np.full(n_target, values[0])
    x_old = np.linspace(0.0, 1.0, len(values))
    x_new = np.linspace(0.0, 1.0, n_target)
    return np.interp(x_new, x_old, values)

def impute_missing_seasons_ratings(df_ratings, df_long):
    """
    对缺失整个赛季的收视率进行插值：
    使用相邻赛季的周内曲线按季内位置重采样并取均值。
    """
    df = df_ratings.copy()
    
    seasons_main = sorted(df_long['season'].dropna().unique().tolist())
    seasons_ratings = sorted(df['season'].dropna().unique().tolist())
    missing_seasons = [s for s in seasons_main if s not in seasons_ratings]
    
    if not missing_seasons:
        return df
    
    # 统计各赛季的有效周数（有评分的周）
    valid_weeks = (
        df_long[df_long['score'].notna()]
        .groupby(['season', 'week'])
        .size()
        .reset_index()
    )
    max_week_by_season = valid_weeks.groupby('season')['week'].max().to_dict()
    
    for season in missing_seasons:
        n_weeks = int(max_week_by_season.get(season, 0))
        if n_weeks == 0:
            continue
        
        neighbors = [s for s in [season - 1, season + 1] if s in seasons_ratings]
        rows = []
        
        metric = 'viewers_millions'
        series_list = []
        for nb in neighbors:
            s = (
                df[df['season'] == nb]
                .sort_values('week')[metric]
                .astype(float)
            )
            s = pd.Series(s).interpolate(limit_direction='both').values
            series_list.append(_resample_series(s, n_weeks))
        
        if series_list:
            viewers_imputed = np.nanmean(np.vstack(series_list), axis=0)
        else:
            viewers_imputed = np.full(n_weeks, np.nan)
        
        for week in range(1, n_weeks + 1):
            rows.append({
                'season': season,
                'week': week,
                'air_date': pd.NaT,
                'viewers_millions': viewers_imputed[week - 1],
            })
        
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
        print(f"  - 缺失赛季插值: season {season}, {n_weeks} 周")
    
    return df

# ============================================================
# 4. 异常值检测与处理
# ============================================================
def detect_and_handle_outliers(df_long, method='clip'):
    """
    检测并处理得分异常值
    method: 'clip' 截断到合理范围 / 'flag' 仅标记
    """
    df = df_long.copy()
    
    # 得分合理范围: 1-10 (但有 bonus 分可能到11)
    score_min, score_max = 0, 11
    
    # 统计异常值
    outliers_low = (df['score'] < score_min) & df['score'].notna()
    outliers_high = (df['score'] > score_max) & df['score'].notna()
    
    log(f"  - 异常值检测: <{score_min}: {outliers_low.sum()}, >{score_max}: {outliers_high.sum()}")

    # 说明：>10 的分数可能来自 bonus/team 等机制；这里默认不强行修改原始分数。
    df['score_is_outlier'] = (outliers_low | outliers_high).astype(int)
    df['score_capped'] = df['score'].clip(lower=score_min, upper=score_max)
    if method == 'clip':
        df['score'] = df['score_capped']
    
    return df

# ============================================================
# 5. 衍生特征计算
# ============================================================
def compute_derived_features(df_long, df_info):
    """
    计算衍生特征：
    - 每周总分、平均分
    - 周内排名（并列取均值）
    - 排名变化
    - 投票规则标记
    """
    df = df_long.copy()
    if 'score_capped' not in df.columns:
        df['score_capped'] = df['score']
    if 'score_is_outlier' not in df.columns:
        df['score_is_outlier'] = 0

    # 保障 df_info 唯一性（避免 merge 后重复记录）
    df_info = df_info.drop_duplicates(subset=['season', 'celebrity_name']).copy()

    # 按 season + celebrity + week 聚合得分
    # 注意：如果该周全部为缺失分数，sum(min_count=1) 会返回 NaN（而不是 0）
    weekly_scores = df.groupby(['season', 'celebrity_name', 'week'], as_index=False).agg(
        total_score=('score', lambda s: s.sum(min_count=1)),
        avg_score=('score', 'mean'),
        total_score_capped=('score_capped', lambda s: s.sum(min_count=1)),
        avg_score_capped=('score_capped', 'mean'),
        num_judges=('score', 'count'),
        num_outlier_scores=('score_is_outlier', 'sum'),
        eliminated_week=('eliminated_week', 'first'),
        placement=('placement', 'first')
    )

    # 删除淘汰/退赛后周次的记录
    weekly_scores = weekly_scores[
        (weekly_scores['eliminated_week'].isna()) |
        (weekly_scores['week'] <= weekly_scores['eliminated_week'])
    ]

    # 仅保留“该赛季确实播出”的周：该周至少有一个选手有评委分数
    season_week_has_scores = (
        weekly_scores.assign(_has_scores=weekly_scores['num_judges'] > 0)
        .groupby(['season', 'week'], as_index=False)['_has_scores']
        .any()
        .rename(columns={'_has_scores': 'season_week_has_scores'})
    )
    weekly_scores = weekly_scores.merge(season_week_has_scores, on=['season', 'week'], how='left')
    weekly_scores = weekly_scores[weekly_scores['season_week_has_scores']].drop(columns=['season_week_has_scores'])

    # Task 1/2：标签与约束字段
    weekly_scores['active_this_week'] = 1
    weekly_scores['eliminated_this_week'] = (
        (weekly_scores['eliminated_week'].notna()) &
        (weekly_scores['eliminated_week'] != 99) &
        (weekly_scores['eliminated_week'] == weekly_scores['week'])
    ).astype(int)
    weekly_scores['n_remaining'] = weekly_scores.groupby(['season', 'week'])['celebrity_name'].transform('size')

    # 计算周内评委排名（并列取均值）
    weekly_scores['weekly_rank'] = weekly_scores.groupby(['season', 'week'])['total_score'].rank(
        method='average',
        ascending=False
    )
    weekly_scores['judges_rank'] = weekly_scores['weekly_rank']

    # Task 2：百分比法所需的评委分数占比
    weekly_scores['week_total_judges_score'] = weekly_scores.groupby(['season', 'week'])['total_score'].transform(
        lambda s: s.sum(min_count=1)
    )
    weekly_scores['judges_percent'] = weekly_scores['total_score'] / weekly_scores['week_total_judges_score']

    # 动量/累积特征（Task 1/4 常用）
    weekly_scores = weekly_scores.sort_values(['season', 'celebrity_name', 'week'], kind='mergesort')
    weekly_scores['prev_weekly_rank'] = weekly_scores.groupby(['season', 'celebrity_name'])['weekly_rank'].shift(1)
    weekly_scores['rank_change'] = weekly_scores['prev_weekly_rank'] - weekly_scores['weekly_rank']  # 正值=排名上升
    weekly_scores['prev_total_score'] = weekly_scores.groupby(['season', 'celebrity_name'])['total_score'].shift(1)
    weekly_scores['prev_avg_score'] = weekly_scores.groupby(['season', 'celebrity_name'])['avg_score'].shift(1)
    weekly_scores['cumulative_avg_score'] = (
        weekly_scores.groupby(['season', 'celebrity_name'])['avg_score']
        .expanding()
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    
    # 添加投票规则标记
    # S1-2, S28-34: 排名制 (rank-based)
    # S3-27: 百分比制 (percentage-based)
    def get_voting_method(season):
        if season in [1, 2] or season >= 28:
            return 'rank-based'
        else:
            return 'percentage-based'
    
    weekly_scores['voting_method'] = weekly_scores['season'].apply(get_voting_method)
    
    # 合并选手基本信息
    df_features = weekly_scores.merge(
        df_info[['celebrity_name', 'season', 'celebrity_industry', 
                 'celebrity_homestate', 'celebrity_homecountry/region',
                 'celebrity_age_during_season', 'ballroom_partner']],
        on=['celebrity_name', 'season'],
        how='left'
    )

    # 数值字段类型统一（便于后续回归/分层模型）
    df_features['celebrity_age_during_season'] = pd.to_numeric(df_features['celebrity_age_during_season'], errors='coerce')
    
    log(f"[OK] 衍生特征计算完成: {df_features.shape[0]} 条记录")
    log(f"  - 投票规则: rank-based {(df_features['voting_method']=='rank-based').sum()} 条, "
        f"percentage-based {(df_features['voting_method']=='percentage-based').sum()} 条")
    return df_features

# ============================================================
# 6. Bottom Two 数据解析
# ============================================================
def parse_bottom_two(df_bottom, df_info):
    """解析 bottom_two 列，提取各选手，并补全选手全名"""
    df_map = df_info[['season', 'celebrity_name', 'ballroom_partner']].drop_duplicates().copy()
    df_map['celebrity_first'] = df_map['celebrity_name'].str.split().str[0]
    df_map['partner_first'] = df_map['ballroom_partner'].str.split().str[0]
    
    celeb_name_by_season = (
        df_map.groupby('season')['celebrity_name']
        .apply(lambda s: set(s.dropna()))
        .to_dict()
    )
    celeb_first_by_season = {}
    for season, g in df_map.groupby('season'):
        celeb_first_by_season[season] = dict(zip(g['celebrity_first'], g['celebrity_name']))
    records = []
    unmatched = 0
    
    for _, row in df_bottom.iterrows():
        season = row['season']
        week = row['week']
        pairs = str(row['bottom_two']).split(' | ')
        
        for i, pair in enumerate(pairs):
            # 解析 "Name & Partner" 格式
            if ' & ' in pair:
                celebrity = pair.split(' & ')[0].strip()
            else:
                celebrity = pair.strip()
            
            # 用数据表补全选手全名（优先精确匹配，否则用首名映射）
            season_full_names = celeb_name_by_season.get(season, set())
            if celebrity in season_full_names:
                full_name = celebrity
            else:
                first = celebrity.split()[0] if celebrity else celebrity
                full_name = celeb_first_by_season.get(season, {}).get(first, celebrity)
                if full_name == celebrity:
                    unmatched += 1
            
            records.append({
                'season': season,
                'week': week,
                'celebrity_name': full_name
            })
    
    df_parsed = pd.DataFrame(records)
    log(f"[OK] Bottom Two 数据解析完成: {df_parsed.shape[0]} 条记录")
    if unmatched > 0:
        log(f"  - 未匹配到全名的记录: {unmatched} 条")
    return df_parsed

# ============================================================
# 7. 数据标准化
# ============================================================
def standardize_features(df, columns, method='zscore'):
    """
    对指定列进行标准化
    method: 'zscore' / 'minmax'
    """
    df = df.copy()
    
    for col in columns:
        if col not in df.columns:
            continue
        
        values = df[col].dropna()
        if len(values) == 0:
            continue
        
        if method == 'zscore':
            mean, std = values.mean(), values.std()
            if std > 0:
                df[f'{col}_zscore'] = (df[col] - mean) / std
        elif method == 'minmax':
            min_val, max_val = values.min(), values.max()
            if max_val > min_val:
                df[f'{col}_minmax'] = (df[col] - min_val) / (max_val - min_val)
    
    return df

# ============================================================
# 8. 数据整合
# ============================================================
def merge_all_data(df_features, df_ratings, df_bottom):
    """整合所有数据源"""
    df = df_features.copy()
    
    # 收视率按 season/week 聚合，避免一周多条导致重复
    df_ratings_agg = df_ratings.copy()
    if not df_ratings_agg.empty:
        df_ratings_agg['air_date'] = pd.to_datetime(df_ratings_agg['air_date'], errors='coerce')
        df_ratings_agg = df_ratings_agg.groupby(['season', 'week'], as_index=False).agg(
            viewers_millions=('viewers_millions', 'mean'),
            air_date=('air_date', 'min')
        )

    # 合并收视率
    df = df.merge(
        df_ratings_agg[['season', 'week', 'viewers_millions', 'air_date']],
        on=['season', 'week'],
        how='left'
    )
    
    # 标记 bottom two
    df_bottom = df_bottom.copy()
    df_bottom['in_bottom_two'] = 1
    df = df.merge(
        df_bottom[['season', 'week', 'celebrity_name', 'in_bottom_two']],
        on=['season', 'week', 'celebrity_name'],
        how='left'
    )

    # bottom two 数据并非覆盖所有周：仅对“有该周记录”的 (season, week) 才可视为已知
    bottom_two_known_pairs = set(
        df_bottom[['season', 'week']].dropna().astype(int).itertuples(index=False, name=None)
    )
    df['bottom_two_known'] = df.apply(
        lambda r: int((int(r['season']), int(r['week'])) in bottom_two_known_pairs),
        axis=1
    )
    df.loc[df['bottom_two_known'] == 1, 'in_bottom_two'] = df.loc[df['bottom_two_known'] == 1, 'in_bottom_two'].fillna(0)
    df.loc[df['bottom_two_known'] == 0, 'in_bottom_two'] = np.nan
    df.loc[df['bottom_two_known'] == 1, 'in_bottom_two'] = df.loc[df['bottom_two_known'] == 1, 'in_bottom_two'].astype(int)

    # 缺失指示（便于不确定性/缺失机制建模）
    df['has_ratings'] = df['viewers_millions'].notna().astype(int)

    log(f"[OK] 数据整合完成: {df.shape[0]} 行, {df.shape[1]} 列")
    return df

# ============================================================
# 主函数
# ============================================================
def main():
    log("=" * 60)
    log("DWTS 数据预处理 Pipeline")
    log("=" * 60)
    
    # 1. 加载数据
    data = load_raw_data()
    
    # 2. 主数据集处理
    log("\n[1/6] 主数据集转换...")
    df_long, df_info = reshape_main_data(data['main'])

    # 3. 异常值处理
    log("\n[2/6] 异常值检测与处理...")
    df_long = detect_and_handle_outliers(df_long, method='flag')

    # 4. 收视率插值
    log("\n[3/6] 收视率缺失值插值...")
    df_ratings = impute_ratings(data['ratings'])
    df_ratings = impute_missing_seasons_ratings(df_ratings, df_long)
    # 补完缺失赛季后再次用锚点填充 air_date
    df_ratings = fill_missing_air_dates_from_anchor(df_ratings)

    # 5. Bottom Two 解析
    log("\n[4/6] Bottom Two 解析...")
    df_bottom = parse_bottom_two(data['bottom_two'], df_info)

    # 6. 衍生特征计算
    log("\n[5/6] 衍生特征计算...")
    df_features = compute_derived_features(df_long, df_info)

    # 7. 标准化与整合
    log("\n[6/6] 数据标准化与整合...")
    df_features = standardize_features(df_features, ['total_score', 'avg_score'])
    df_ratings = standardize_features(df_ratings, ['viewers_millions'])

    # 8. 整合
    df_merged = merge_all_data(df_features, df_ratings, df_bottom)

    # 9. 保存结果
    log("\n" + "=" * 60)
    log("保存处理后数据...")

    # 空字符串统一写为缺失值，避免留空
    df_long = fill_empty_as_missing(df_long)
    df_features = fill_empty_as_missing(df_features)
    df_ratings = fill_empty_as_missing(df_ratings)
    df_bottom = fill_empty_as_missing(df_bottom)
    df_merged = fill_empty_as_missing(df_merged)
    df_info = fill_empty_as_missing(df_info)
    
    df_long.to_csv(PROCESSED_DIR / "contestants_long.csv", index=False, na_rep='NA')
    log("  -> contestants_long.csv")
    
    df_features.to_csv(PROCESSED_DIR / "contestants_features.csv", index=False, na_rep='NA')
    log("  -> contestants_features.csv")
    
    df_ratings = df_ratings.sort_values(['season', 'week'], kind='mergesort')
    df_ratings.to_csv(PROCESSED_DIR / "ratings_clean.csv", index=False, na_rep='NA')
    log("  -> ratings_clean.csv")

    df_bottom.to_csv(PROCESSED_DIR / "bottom_two_parsed.csv", index=False, na_rep='NA')
    log("  -> bottom_two_parsed.csv")
    
    df_merged.to_csv(PROCESSED_DIR / "merged_data.csv", index=False, na_rep='NA')
    log("  -> merged_data.csv")
    
    df_info.to_csv(PROCESSED_DIR / "contestants_info.csv", index=False, na_rep='NA')
    log("  -> contestants_info.csv")
    
    log("\n" + "=" * 60)
    log("[OK] 预处理完成!")
    log("=" * 60)
    
    return df_merged

if __name__ == "__main__":
    df = main()
