import pandas as pd
import numpy as np

def _sem_agg_join(left_join_column, left_df, right_join_column, right_df):
    """
    Perform a left join with aggregations on historical demand data to avoid data leakage.
    
    For each row in left_df, we aggregate historical measurements from right_df where:
    - zeit_messung < left_df.zeit (ensuring no future data leakage)
    
    This creates 8 features that capture historical demand patterns for the same wochenstunde.
    """
    
    # Create copies to avoid modifying originals
    left_df = left_df.copy()
    right_df = right_df.copy()
    
    # Ensure datetime columns are properly typed
    left_df['zeit'] = pd.to_datetime(left_df['zeit'])
    right_df['zeit_messung'] = pd.to_datetime(right_df['zeit_messung'])
    
    # Add original index to left_df to track rows after operations
    left_df = left_df.reset_index().rename(columns={'index': 'left_index'})
    
    # Create a temporary key for the merge
    left_df['_merge_key'] = left_df[left_join_column]
    right_df['_merge_key'] = right_df[right_join_column]
    
    # Perform the merge to align left and right data
    merged = pd.merge(
        left_df,
        right_df,
        on='_merge_key',
        how='left',
        suffixes=('_left', '_right')
    )
    
    # Filter out rows where measurement time is not strictly before the target time
    # This is critical to avoid data leakage
    filtered = merged[merged['zeit_messung'] < merged['zeit']]
    
    # For each left_df row, aggregate the filtered right_df measurements
    # Group by the original left_df index to compute aggregations per row
    grouped = filtered.groupby('left_index')
    
    # 1. Mean of verbrauch_messung: average historical demand for the same wochenstunde
    #    Captures typical demand level for that hour of the week
    mean_demand = grouped['verbrauch_messung'].mean()
    
    # 2. Standard deviation of verbrauch_messung: volatility of historical demand
    #    High volatility indicates less predictable demand patterns
    std_demand = grouped['verbrauch_messung'].std()
    
    # 3. Minimum verbrauch_messung: lowest observed demand for this hour of week
    #    Represents the minimum baseline demand in typical conditions
    min_demand = grouped['verbrauch_messung'].min()
    
    # 4. Maximum verbrauch_messung: highest observed demand for this hour of week
    #    Represents peak demand levels for that hour of the week
    max_demand = grouped['verbrauch_messung'].max()
    
    # 5. Count of measurements: number of historical observations
    #    Helps the model understand how reliable the aggregates are (more data = more confidence)
    count_measurements = grouped['verbrauch_messung'].count()
    
    # 6. Difference from 24h ago demand: (mean_demand - verbrauch_vor_24h)
    #    Captures how current hour's typical demand compares to yesterday's same hour
    #    Helps the model detect deviations from the weekly pattern
    diff_from_yesterday = mean_demand - left_df.set_index('left_index')['verbrauch_vor_24h']
    
    # 7. Skewness of verbrauch_messung: asymmetry in the historical demand distribution
    #    Helps detect if extreme values are more likely on one side
    skew_demand = grouped['verbrauch_messung'].skew()
    
    # 8. Median of verbrauch_messung: robust central tendency measure
    #    Less sensitive to outliers than mean, useful for identifying typical demand
    median_demand = grouped['verbrauch_messung'].median()
    
    # Create dataframe with all features, reindexing to match left_df
    all_indices = left_df['left_index']
    
    feature_df = pd.DataFrame({
        'mean_demand_same_wochenstunde': mean_demand.reindex(all_indices, fill_value=right_df['verbrauch_messung'].mean()),
        'std_demand_same_wochenstunde': std_demand.reindex(all_indices, fill_value=right_df['verbrauch_messung'].std()),
        'min_demand_same_wochenstunde': min_demand.reindex(all_indices, fill_value=right_df['verbrauch_messung'].min()),
        'max_demand_same_wochenstunde': max_demand.reindex(all_indices, fill_value=right_df['verbrauch_messung'].max()),
        'count_measurements_same_wochenstunde': count_measurements.reindex(all_indices, fill_value=0),
        'diff_mean_demand_vs_yesterday': diff_from_yesterday.reindex(all_indices, fill_value=0),
        'skew_demand_same_wochenstunde': skew_demand.reindex(all_indices, fill_value=0),
        'median_demand_same_wochenstunde': median_demand.reindex(all_indices, fill_value=right_df['verbrauch_messung'].median())
    }, index=all_indices)
    
    # Merge original left_df columns with the new features
    # Reorder to match original left_df column order + new features
    result_df = pd.concat([
        left_df.set_index('left_index')[['zeit', 'wochenstunde', 'verbrauch_vor_24h']],
        feature_df
    ], axis=1)
    
    # Return in the requested format (original columns + new features)
    return result_df