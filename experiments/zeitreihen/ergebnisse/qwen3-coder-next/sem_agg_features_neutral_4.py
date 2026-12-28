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
    - Aggregating by 'wochenstunde_messung' groups all historical measurements for the same hour-of-week.
    - Since this is time series regression, we assume that the distribution of demand at a given hour-of-week
      is stationary over time (or at least useful for short-term forecasting).
    - We use past demand aggregates to capture typical demand levels and variability for each hour-of-week.
    
    Features generated:
    1. mean_verbrauch_by_wochenstunde: Expected demand for this hour-of-week (central tendency)
    2. std_verbrauch_by_wochenstunde: Volatility/risk of demand at this hour-of-week
    3. min_verbrauch_by_wochenstunde: Lower bound of typical demand (for anomaly detection)
    4. max_verbrauch_by_wochenstunde: Upper bound of typical demand (for anomaly detection)
    5. median_verbrauch_by_wochenstunde: Robust central tendency (less sensitive to outliers than mean)
    6. count_verbrauch_by_wochenstunde: Number of historical observations (proxy for data reliability)
    7. skew_verbrauch_by_wochenstunde: Asymmetry of demand distribution (e.g., frequent low peaks vs rare high peaks)
    8. cv_verbrauch_by_wochenstunde (Coefficient of Variation): Relative volatility (unitless, comparable across scales)
    """
    
    # Group right_df by the right_join_column and compute aggregations on verbrauch_messung
    agg_features = right_df.groupby(right_join_column)['verbrauch_messung'].agg(
        mean_verbrauch_by_wochenstunde='mean',
        std_verbrauch_by_wochenstunde='std',
        min_verbrauch_by_wochenstunde='min',
        max_verbrauch_by_wochenstunde='max',
        median_verbrauch_by_wochenstunde='median',
        count_verbrauch_by_wochenstunde='count',
        skew_verbrauch_by_wochenstunde=lambda x: x.skew()
    ).reset_index()
    
    # Compute coefficient of variation (CV) = std / mean; handle division by zero
    agg_features['cv_verbrauch_by_wochenstunde'] = (
        agg_features['std_verbrauch_by_wochenstunde'] / agg_features['mean_verbrauch_by_wochenstunde']
    ).fillna(0.0)
    
    # Left join the aggregated features onto the left_df using the join columns
    result_df = left_df.merge(
        agg_features,
        left_on=left_join_column,
        right_on=right_join_column,
        how='left'
    )
    
    # Drop the right_join_column to avoid duplication
    result_df = result_df.drop(columns=[right_join_column])
    
    return result_df