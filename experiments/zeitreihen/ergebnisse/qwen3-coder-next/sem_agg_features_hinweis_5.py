import pandas as pd
import numpy as np

def _sem_agg_join(left_join_column, left_df, right_join_column, right_df):
    """
    Perform a left join with aggregations on historical demand data to avoid data leakage.
    
    The function:
    1. Merges left_df with right_df on the specified join columns
    2. For each row in left_df, aggregates only historical data (from right_df) where:
       - zeit_messung < left_df.zeit (to avoid using future data)
       - or same day but earlier in the week (to be more precise about time)
    3. Generates 8 engineered features using various aggregations
    """
    
    # Create a copy to avoid modifying originals
    left_df = left_df.copy()
    right_df = right_df.copy()
    
    # Ensure datetime columns are properly typed
    left_df['zeit'] = pd.to_datetime(left_df['zeit'])
    right_df['zeit_messung'] = pd.to_datetime(right_df['zeit_messung'])
    
    # Create day column for filtering by date (to avoid leakage within same day)
    left_df['date'] = left_df['zeit'].dt.date
    right_df['date_messung'] = right_df['zeit_messung'].dt.date
    
    # Initialize list to collect aggregated features
    aggregated_features = []
    
    # For each row in left_df, we need to aggregate only rows from right_df that occurred
    # strictly before that row's time (to avoid data leakage)
    # We'll do this efficiently by merging and filtering
    
    # First, perform a left join to associate each left row with all potential matching right rows
    # We join on the join column to limit the search space
    merged = left_df.merge(
        right_df,
        left_on=left_join_column,
        right_on=right_join_column,
        how='left',
        suffixes=('_left', '_right')
    )
    
    # Filter out rows where right_df measurement is on or after the left_df timestamp
    # This ensures we only use past data (no leakage)
    # We compare full timestamps: zeit_messung < zeit
    merged = merged[merged['zeit_messung'] < merged['zeit']]
    
    # Now aggregate per left_df row (identified by index)
    # We'll compute aggregations on verbrauch_messung for the filtered data
    
    # Group by the original left_df index to aggregate
    # Since we lost the index in the merge, we need to preserve it
    left_df_reset = left_df.reset_index().rename(columns={'index': 'original_index'})
    
    # Re-merge with original index to track which left row each right row belongs to
    merged_with_index = left_df_reset.merge(
        right_df,
        left_on=left_join_column,
        right_on=right_join_column,
        how='left'
    )
    
    # Now filter for valid historical data (zeit_messung < zeit)
    merged_with_index['zeit_left'] = pd.to_datetime(merged_with_index['zeit'])
    merged_with_index['zeit_messung'] = pd.to_datetime(merged_with_index['zeit_messung'])
    merged_with_index = merged_with_index[merged_with_index['zeit_messung'] < merged_with_index['zeit_left']]
    
    # Create groups by original_index to aggregate
    # Use groupby on original_index to compute aggregations
    grouped = merged_with_index.groupby('original_index')['verbrauch_messung']
    
    # Compute aggregations for 8 features:
    
    # 1. Mean of historical demand values for the same wochenstunde (hour of week)
    #    Rationale: Provides a baseline expectation for demand at this hour of the week,
    #    accounting for weekly seasonality patterns. This is more stable than raw recent values.
    feature_mean = grouped.mean().rename('verbrauch_messung_mean_wochenstunde')
    
    # 2. Standard deviation of historical demand values for the same wochenstunde
    #    Rationale: Captures the variability/uncertainty in demand at this hour of the week.
    #    High std may indicate unstable or unpredictable demand patterns.
    feature_std = grouped.std().rename('verbrauch_messung_std_wochenstunde')
    
    # 3. Minimum historical demand for the same wochenstunde
    #    Rationale: Represents the lowest observed demand at this hour, useful for understanding
    #    lower bound behavior and detecting unusually low demand events.
    feature_min = grouped.min().rename('verbrauch_messung_min_wochenstunde')
    
    # 4. Maximum historical demand for the same wochenstunde
    #    Rationale: Represents the highest observed demand at this hour, useful for understanding
    #    peak demand and capacity planning at this time.
    feature_max = grouped.max().rename('verbrauch_messung_max_wochenstunde')
    
    # 5. Median historical demand for the same wochenstunde
    #    Rationale: More robust to outliers than mean, provides central tendency resistant to extreme values.
    feature_median = grouped.median().rename('verbrauch_messung_median_wochenstunde')
    
    # 6. Count of historical measurements for the same wochenstunde
    #    Rationale: Indicates how much historical data is available for this hour of the week.
    #    Low counts may signal low data reliability or recent changes in demand patterns.
    feature_count = grouped.count().rename('verbrauch_messung_count_wochenstunde')
    
    # 7. Skewness of historical demand distribution for the same wochenstunde
    #    Rationale: Captures asymmetry in demand distribution, indicating frequency of extreme high/low values.
    #    Skewness helps understand tail risk and asymmetric patterns in demand.
    def skew_func(x):
        if len(x) < 3:
            return np.nan
        return pd.Series(x).skew()
    
    feature_skew = grouped.apply(skew_func).rename('verbrauch_messung_skew_wochenstunde')
    
    # 8. 75th percentile of historical demand for the same wochenstunde
    #    Rationale: Represents demand level exceeded only 25% of the time at this hour.
    #    Useful for capacity planning and understanding high-demand thresholds.
    def percentile75_func(x):
        if len(x) == 0:
            return np.nan
        return np.percentile(x, 75)
    
    feature_p75 = grouped.apply(percentile75_func).rename('verbrauch_messung_p75_wochenstunde')
    
    # Combine all features into a single dataframe
    features_df = pd.concat([
        feature_mean,
        feature_std,
        feature_min,
        feature_max,
        feature_median,
        feature_count,
        feature_skew,
        feature_p75
    ], axis=1)
    
    # Merge the features back to the original left_df using the original_index
    left_df = left_df.reset_index().rename(columns={'index': 'original_index'})
    left_df = left_df.merge(features_df, on='original_index', how='left')
    
    # Drop the helper columns and return only the original columns plus the new features
    left_df = left_df.drop(columns=['original_index', 'date'])
    
    return left_df