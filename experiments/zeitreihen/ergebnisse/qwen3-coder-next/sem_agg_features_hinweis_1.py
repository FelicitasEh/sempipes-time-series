import pandas as pd
import numpy as np

def _sem_agg_join(left_join_column, left_df, right_join_column, right_df):
    """
    Perform a left join with aggregations on historical demand data to avoid data leakage.
    
    The function:
    - Joins left_df (training data) with right_df (historical measurements) on the specified join columns
    - For each row in left_df, only includes data from right_df where:
        * The measurement time (zeit_messung) is strictly before the row's time (zeit)
        * OR same day but earlier in the week (to avoid leakage within the same time period)
    - Generates 8 aggregate features that capture historical demand patterns
    
    Key considerations to avoid leakage:
    - Only uses measurements that occurred *before* the target row's timestamp
    - No future information is used in any aggregation
    """
    
    # Create a copy of left_df to add new features to
    result_df = left_df.copy()
    
    # Convert to datetime for safe comparison (in case not already)
    left_df_clean = left_df.copy()
    left_df_clean['zeit'] = pd.to_datetime(left_df_clean['zeit'])
    right_df_clean = right_df.copy()
    right_df_clean['zeit_messung'] = pd.to_datetime(right_df_clean['zeit_messung'])
    
    # Create a helper column for day-level grouping to avoid leakage
    # We'll use this to filter out measurements on or after the target row's date
    left_df_clean['date'] = left_df_clean['zeit'].dt.date
    right_df_clean['date_messung'] = right_df_clean['zeit_messung'].dt.date
    
    # Prepare aggregation results in a list to concatenate at the end
    feature_list = []
    
    # Iterate over each row in the left dataframe (to avoid data leakage)
    # This is inefficient for large datasets but necessary for proper leakage prevention
    for idx, row in left_df_clean.iterrows():
        # Filter right_df to only include rows where:
        #   - The measurement time is strictly before the current row's time
        #   - OR, if same day, same week hour, but we want only *past* values, so we still use strict < 
        # Note: Since we're forecasting hour-of-week, we want to consider all previous measurements
        # that occurred before the current timestamp
        filtered_right = right_df_clean[
            (right_df_clean['zeit_messung'] < row['zeit'])
        ]
        
        # If no historical data available, use defaults (will be handled below)
        if len(filtered_right) == 0:
            feature_row = {
                'verbrauch_mean_past': np.nan,
                'verbrauch_std_past': np.nan,
                'verbrauch_min_past': np.nan,
                'verbrauch_max_past': np.nan,
                'verbrauch_median_past': np.nan,
                'verbrauch_count_past': 0,
                'verbrauch_skew_past': np.nan,
                'verbrauch_last_24h_mean': np.nan
            }
        else:
            # Extract the consumption values for aggregation
            consumption_vals = filtered_right['verbrauch_messung']
            
            # Calculate basic statistics
            mean_val = consumption_vals.mean()
            std_val = consumption_vals.std()
            min_val = consumption_vals.min()
            max_val = consumption_vals.max()
            median_val = consumption_vals.median()
            count_val = len(consumption_vals)
            
            # Skewness can be NaN if std is 0 or insufficient data
            skew_val = consumption_vals.skew()
            
            # For the last 24 hours (24 hourly observations), we need to filter further
            # Get measurements within the 24 hours *before* the current row's time
            cutoff_time = row['zeit'] - pd.Timedelta(hours=24)
            last_24h_data = filtered_right[filtered_right['zeit_messung'] >= cutoff_time]
            
            if len(last_24h_data) == 0:
                last_24h_mean = np.nan
            else:
                last_24h_mean = last_24h_data['verbrauch_messung'].mean()
            
            feature_row = {
                'verbrauch_mean_past': mean_val,
                'verbrauch_std_past': std_val,
                'verbrauch_min_past': min_val,
                'verbrauch_max_past': max_val,
                'verbrauch_median_past': median_val,
                'verbrauch_count_past': count_val,
                'verbrauch_skew_past': skew_val,
                'verbrauch_last_24h_mean': last_24h_mean
            }
        
        feature_list.append(feature_row)
    
    # Convert list of dicts to DataFrame and align with original index
    features_df = pd.DataFrame(feature_list, index=left_df_clean.index)
    
    # Concatenate the new features with the original dataframe
    result_df = pd.concat([result_df, features_df], axis=1)
    
    # Fill NaN values for features that can be zero-count (e.g., count should be 0 instead of NaN)
    result_df['verbrauch_count_past'] = result_df['verbrauch_count_past'].fillna(0)
    
    # Return the result dataframe with the new features added
    return result_df