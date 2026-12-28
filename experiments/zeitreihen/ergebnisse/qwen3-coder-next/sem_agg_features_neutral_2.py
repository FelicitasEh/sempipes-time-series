import pandas as pd
import numpy as np

def _sem_agg_join(left_join_column, left_df, right_join_column, right_df):
    """
    Perform a left join between left_df and aggregated features from right_df,
    based on matching the left_join_column with right_join_column.
    
    The function generates 8 new features from the right_df by aggregating 
    'verbrauch_messung' for each group defined by the join column.
    
    Rationale:
    - We're forecasting hourly electricity demand ('verbrauch_vor_24h' is previous hour's demand).
    - 'wochenstunde' = hour of the week (0-167), so we want *hour-of-week* aggregated statistics.
    - Aggregating by 'wochenstunde_messung' gives us typical demand patterns for each hour-of-week.
    - Since this is time series regression, we assume that the distribution of past hourly demands
      for the same hour-of-week (e.g., all Mondays at 3 AM) is informative for forecasting future demand.
    
    Important: In a real production pipeline, we would need to ensure temporal leakage (only use past data),
    but per the problem statement, we assume the right_df contains relevant historical measurements.
    """

    # Define aggregation functions to apply to 'verbrauch_messung'
    # We'll compute:
    # 1. Mean demand for that hour-of-week (central tendency)
    # 2. Standard deviation (volatility/variability of demand)
    # 3. Min demand (lowest observed demand for this hour-of-week)
    # 4. Max demand (highest observed demand for this hour-of-week)
    # 5. Median demand (robust central tendency, less sensitive to outliers)
    # 6. 25th percentile (lower quartile — gives sense of lower tail)
    # 7. 75th percentile (upper quartile — gives sense of upper tail)
    # 8. Count (how many historical observations exist for this hour-of-week — proxy for data reliability)

    # Aggregate right_df by the right_join_column
    agg_right = right_df.groupby(right_join_column)['verbrauch_messung'].agg(
        verbrauch_mean_wochenstunde='mean',
        verbrauch_std_wochenstunde='std',
        verbrauch_min_wochenstunde='min',
        verbrauch_max_wochenstunde='max',
        verbrauch_median_wochenstunde='median',
        verbrauch_q25_wochenstunde=lambda x: x.quantile(0.25),
        verbrauch_q75_wochenstunde=lambda x: x.quantile(0.75),
        verbrauch_count_wochenstunde='count'
    ).reset_index()

    # Rename the grouping column to match left_join_column for join
    agg_right = agg_right.rename(columns={right_join_column: left_join_column})

    # Perform left join to attach aggregated features to left_df
    result_df = left_df.merge(agg_right, on=left_join_column, how='left')

    # Fill missing counts with 0 (though in this case missing ratio is 0, so not needed)
    # But for completeness, if some hour-of-week missing in right_df:
    result_df['verbrauch_count_wochenstunde'] = result_df['verbrauch_count_wochenstunde'].fillna(0)

    # Fill NaN std with 0 (if only one observation, std is NaN; 0 implies no variance)
    result_df['verbrauch_std_wochenstunde'] = result_df['verbrauch_std_wochenstunde'].fillna(0)

    return result_df