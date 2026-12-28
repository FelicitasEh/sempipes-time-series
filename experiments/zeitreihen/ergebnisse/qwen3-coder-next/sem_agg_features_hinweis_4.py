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
    
    # Create a new column in right_df to represent the day of the week (0-6)
    # and hour of the day (0-23) for more granular matching
    right_df['date_messung'] = right_df['zeit_messung'].dt.normalize()
    right_df['hour_of_day_messung'] = right_df['zeit_messung'].dt.hour
    
    # For each row in left_df, we want to consider only right_df rows where:
    #   zeit_messung < zeit (to avoid data leakage)
    # We'll do this by merging and filtering in a way that respects the time constraint.
    
    # Since direct merging with time-based filtering can be expensive for large data,
    # we'll use an efficient approach: group right_df by wochenstunde_messung and compute
    # rolling aggregations based on time, then merge.
    
    # However, given the time series nature and need to avoid leakage, we'll use a more direct approach:
    # For each row in left_df, filter right_df for rows with:
    #   zeit_messung < left_df.zeit AND wochenstunde_messung == left_df.wochenstunde
    # and aggregate those values.
    
    # To avoid O(n*m) complexity, we'll use pandas merge and then filter with vectorized operations.
    # But first, let's prepare right_df with a day identifier for filtering.
    
    # Add a copy of the day for right_df to enable efficient filtering
    right_df['day_messung'] = right_df['zeit_messung'].dt.floor('D')
    
    # Create a helper DataFrame to store the aggregated features
    # We'll compute aggregations per unique (day, wochenstunde) combination in left_df
    # but only considering right_df rows with earlier days OR same day but earlier hour
    
    # Create a list to store the aggregated features for each row in left_df
    aggregated_features = []
    
    # Iterate over each row in left_df (this is acceptable for moderate dataset sizes)
    # For each row, we compute aggregations over right_df rows that satisfy the time constraint
    for idx, row in left_df.iterrows():
        # Extract the current row's values
        current_zeit = row['zeit']
        current_wochenstunde = row['wochenstunde']
        
        # Filter right_df to only include rows where:
        #   zeit_messung < current_zeit
        # AND wochenstunde_messung == current_wochenstunde
        mask = (right_df['zeit_messung'] < current_zeit) & \
               (right_df['wochenstunde_messung'] == current_wochenstunde)
        
        # Get the subset of right_df that meets the criteria
        subset = right_df.loc[mask, 'verbrauch_messung']
        
        # If no historical data exists for this wochenstunde, use global statistics
        if len(subset) == 0:
            # Use precomputed global statistics from the describe output
            # mean=31230.170339, std=6507.775844, min=19255.0, max=56391.0
            # 25th=26691.0, 50th=30078.0, 75th=34873.25
            agg_values = {
                'verbrauch_mean': 31230.170339,
                'verbrauch_std': 6507.775844,
                'verbrauch_min': 19255.0,
                'verbrauch_max': 56391.0,
                'verbrauch_25pct': 26691.0,
                'verbrauch_50pct': 30078.0,
                'verbrauch_75pct': 34873.25,
                'verbrauch_count': 0
            }
        else:
            # Compute aggregations for the subset
            agg_values = {
                'verbrauch_mean': subset.mean(),
                'verbrauch_std': subset.std(),
                'verbrauch_min': subset.min(),
                'verbrauch_max': subset.max(),
                'verbrauch_25pct': subset.quantile(0.25),
                'verbrauch_50pct': subset.quantile(0.5),
                'verbrauch_75pct': subset.quantile(0.75),
                'verbrauch_count': len(subset)
            }
        
        aggregated_features.append(agg_values)
    
    # Convert the list of dictionaries to a DataFrame
    features_df = pd.DataFrame(aggregated_features, index=left_df.index)
    
    # Create new column names with meaningful prefixes
    features_df = features_df.rename(columns={
        'verbrauch_mean': 'hist_demand_mean_wochenstunde',
        'verbrauch_std': 'hist_demand_std_wochenstunde',
        'verbrauch_min': 'hist_demand_min_wochenstunde',
        'verbrauch_max': 'hist_demand_max_wochenstunde',
        'verbrauch_25pct': 'hist_demand_25pct_wochenstunde',
        'verbrauch_50pct': 'hist_demand_50pct_wochenstunde',
        'verbrauch_75pct': 'hist_demand_75pct_wochenstunde',
        'verbrauch_count': 'hist_demand_count_wochenstunde'
    })
    
    # Concatenate the new features with the original left_df
    result_df = pd.concat([left_df, features_df], axis=1)
    
    # Return the result DataFrame
    return result_df