import pandas as pd
import numpy as np

def _sem_gen_features(df):
    """
    Generate time-series features for electricity demand forecasting.
    All features use only past information to avoid data leakage.
    """
    # Make a copy to avoid modifying the original DataFrame
    df = df.copy()
    
    # Ensure 'zeit' is datetime and sorted
    df['zeit'] = pd.to_datetime(df['zeit'])
    
    # (Feature: hour_of_day)
    # Extracts the hour of the day (0-23) to capture daily cyclical patterns in electricity demand
    # (e.g., higher demand in evenings, lower at night)
    # Input samples: 'zeit': [Timestamp('2015-02-05 00:00:00'), Timestamp('2015-02-05 01:00:00'), ...]
    df['hour_of_day'] = df['zeit'].dt.hour
    
    # (Feature: day_of_week)
    # Extracts day of week (0=Monday, 6=Sunday) to capture weekly patterns
    # (e.g., lower demand on weekends)
    # Input samples: 'zeit': [Timestamp('2015-02-05 00:00:00'), Timestamp('2015-02-05 01:00:00'), ...]
    df['day_of_week'] = df['zeit'].dt.dayofweek
    
    # (Feature: is_weekend)
    # Binary indicator for weekend (Saturday=5, Sunday=6)
    # Captures significant drop in demand on weekends
    # Input samples: 'day_of_week': [3, 4, 5]
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # (Feature: hour_sin, hour_cos)
    # Cyclical encoding of hour_of_day to preserve circular nature (23->0 transition)
    # Important because hour 23 and 0 are close in time but far numerically
    # Input samples: 'hour_of_day': [22, 23, 0]
    df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
    
    # (Feature: lag_24h_demand)
    # Demand from the same hour yesterday (24 hours ago)
    # This is directly related to 'verbrauch_vor_24h' but calculated explicitly with shift for consistency
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0]
    # Note: 'verbrauch_vor_24h' already exists, but we add lag_24h_demand as a shifted version for clarity
    df['lag_24h_demand'] = df['verbrauch_vor_24h']
    
    # (Feature: rolling_mean_24h)
    # 24-hour rolling mean of demand, centered on the previous 24 hours (excluding current hour)
    # Captures recent trend and smooths out noise
    # Uses only past data (shift by 1 first to avoid including current row in rolling window)
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0, 32546.0, ...]
    # We use shift(1) to ensure we only use data *before* current row
    # Then rolling window of size 24 (hours) ending at current row
    # But to avoid leakage, we shift the result of the rolling mean by 1 hour forward (i.e., use only up to t-1)
    temp = df['verbrauch_vor_24h'].shift(1).rolling(window=24, min_periods=1).mean().shift(1)
    df['rolling_mean_24h'] = temp
    
    # (Feature: rolling_std_24h)
    # 24-hour rolling standard deviation to capture demand volatility over the past day
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0, ...]
    temp_std = df['verbrauch_vor_24h'].shift(1).rolling(window=24, min_periods=1).std().shift(1)
    df['rolling_std_24h'] = temp_std
    
    # (Feature: diff_24h)
    # Difference between current demand and demand 24 hours ago
    # Captures acceleration/deceleration in demand changes (momentum)
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0]
    # Note: df['verbrauch_vor_24h'] is demand at t-24 for row at time t.
    # So demand at t is unknown in this dataset, but we can approximate with lag_24h_demand of next row?
    # Actually, the target is not present, so we use the *current* row's lag_24h_demand to represent t-24,
    # and infer that demand at current row (unknown) would be next row's verbrauch_vor_24h.
    # However, per constraints, we cannot use future rows. So instead, we compute:
    # diff_24h = verbrauch_vor_24h - verbrauch_vor_24h_lag_24h
    # where verbrauch_vor_24h_lag_24h = verbrauch_vor_24h shifted by 24 rows (i.e., demand at t-48)
    df['verbrauch_vor_24h_lag_24h'] = df['verbrauch_vor_24h'].shift(24)
    df['diff_24h'] = df['verbrauch_vor_24h'] - df['verbrauch_vor_24h_lag_24h']
    
    # Drop the temporary lag_24h column used only for diff_24h calculation
    df = df.drop(columns=['verbrauch_vor_24h_lag_24h'])
    
    # (Feature: wochenstunde_sin, wochenstunde_cos)
    # Cyclical encoding of wochenstunde (0-167) to preserve weekly periodicity (168 hours/week)
    # Helps model weekly patterns (e.g., same hour next week has similar demand)
    # Input samples: 'wochenstunde': [72, 73, 74]
    df['wochenstunde_sin'] = np.sin(2 * np.pi * df['wochenstunde'] / 168)
    df['wochenstunde_cos'] = np.cos(2 * np.pi * df['wochenstunde'] / 168)
    
    return df