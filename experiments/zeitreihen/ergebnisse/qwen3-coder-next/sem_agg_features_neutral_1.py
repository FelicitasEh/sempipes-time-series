import pandas as pd
import numpy as np

def _sem_agg_join(left_join_column, left_df, right_join_column, right_df):
    """
    Perform a left join between left_df and aggregated features from right_df,
    based on matching the left_join_column with right_join_column.
    
    The function generates 8 new features from the right_df by aggregating 
    'verbrauch_messung' for each group defined by 'right_join_column'.
    
    Since this is a time series regression task for electricity demand forecasting,
    the aggregations focus on summarizing historical demand patterns for each 
    hour-of-week (wochenstunde). Features include central tendency, spread, and 
    extreme behavior.
    
    The left_df contains the target time 'zeit' and the hour-of-week 'wochenstunde',
    which will be used to join with the right_df on 'wochenstunde_messung'.
    The right_df contains past measurements of demand ('verbrauch_messung') indexed by
    'zeit_messung' and 'wochenstunde_messung'.
    """
    
    # Create a copy of right_df to avoid modifying the original
    right_df_agg = right_df.copy()
    
    # Extract hour-of-week from 'zeit_messung' to ensure alignment with left_df's 'wochenstunde'
    # However, since 'wochenstunde_messung' is already provided and matches the join key,
    # we trust it. But to be safe and robust, we could recompute it:
    # right_df_agg['wochenstunde_messung'] = right_df_agg['zeit_messung'].dt.dayofweek * 24 + right_df_agg['zeit_messung'].dt.hour
    
    # Group by the join key (hour-of-week) and compute aggregations of 'verbrauch_messung'
    # This gives per-hour-of-week statistics across all historical observations.
    # Why? Electricity demand has strong weekly seasonality, so knowing the typical
    # demand for the same hour-of-week (e.g., "3 AM on Monday") is highly predictive.
    
    grouped = right_df_agg.groupby(right_join_column)['verbrauch_messung']
    
    # Compute aggregations:
    # 1. Mean: typical demand for this hour-of-week (captures seasonal pattern)
    # 2. Std: variability — high std may indicate uncertainty or changing patterns
    # 3. Min/Max: range of historical demand — useful for bounding expectations
    # 4. Skewness: asymmetry in demand distribution — e.g., occasional spikes
    # 5. 95th percentile: captures upper tail behavior (extreme high demand)
    # 6. Count: how many historical observations exist for this hour-of-week
    #    (proxy for data reliability / confidence in the statistics)
    # 7. Median: robust central tendency (less sensitive to outliers than mean)
    # 8. IQR (Interquartile Range): spread of middle 50% — robust measure of variability
    
    agg_stats = pd.DataFrame({
        'verbrauch_mean_wochenstunde': grouped.mean(),
        'verbrauch_std_wochenstunde': grouped.std(),
        'verbrauch_min_wochenstunde': grouped.min(),
        'verbrauch_max_wochenstunde': grouped.max(),
        'verbrauch_skew_wochenstunde': grouped.skew(),
        'verbrauch_p95_wochenstunde': grouped.quantile(0.95),
        'verbrauch_count_wochenstunde': grouped.count(),
        'verbrauch_median_wochenstunde': grouped.median(),
        'verbrauch_iqr_wochenstunde': grouped.quantile(0.75) - grouped.quantile(0.25)
    }).reset_index()
    
    # Rename the join column in agg_stats to match left_df for clean merge
    agg_stats = agg_stats.rename(columns={right_join_column: left_join_column})
    
    # Left join: keep all rows from left_df, add aggregated features
    result_df = left_df.merge(agg_stats, on=left_join_column, how='left')
    
    # Fill missing aggregates (e.g., if some wochenstunde values are rare) with global stats:
    # Why? To avoid NaNs; use global median/mean as fallback.
    # Global median demand is ~30078 (from df.describe), std ~6507.
    # We use robust stats (median, IQR) for imputation to avoid outlier influence.
    
    global_median = right_df['verbrauch_messung'].median()
    global_iqr = right_df['verbrauch_messung'].quantile(0.75) - right_df['verbrauch_messung'].quantile(0.25)
    
    result_df['verbrauch_median_wochenstunde'] = result_df['verbrauch_median_wochenstunde'].fillna(global_median)
    result_df['verbrauch_iqr_wochenstunde'] = result_df['verbrauch_iqr_wochenstunde'].fillna(global_iqr)
    result_df['verbrauch_mean_wochenstunde'] = result_df['verbrauch_mean_wochenstunde'].fillna(global_median)
    result_df['verbrauch_std_wochenstunde'] = result_df['verbrauch_std_wochenstunde'].fillna(global_iqr / 1.35)  # approx conversion
    result_df['verbrauch_min_wochenstunde'] = result_df['verbrauch_min_wochenstunde'].fillna(right_df['verbrauch_messung'].min())
    result_df['verbrauch_max_wochenstunde'] = result_df['verbrauch_max_wochenstunde'].fillna(right_df['verbrauch_messung'].max())
    result_df['verbrauch_skew_wochenstunde'] = result_df['verbrauch_skew_wochenstunde'].fillna(0.0)  # assume symmetry if unknown
    result_df['verbrauch_p95_wochenstunde'] = result_df['verbrauch_p95_wochenstunde'].fillna(
        right_df['verbrauch_messung'].quantile(0.95)
    )
    result_df['verbrauch_count_wochenstunde'] = result_df['verbrauch_count_wochenstunde'].fillna(0)
    
    return result_df