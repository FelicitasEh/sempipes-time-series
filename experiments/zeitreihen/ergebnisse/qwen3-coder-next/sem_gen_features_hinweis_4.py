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
    # Input samples: 'zeit': same as above
    df['day_of_week'] = df['zeit'].dt.dayofweek
    
    # (Feature: is_weekend)
    # Binary indicator for weekend (Saturday=5, Sunday=6)
    # Helps model sharp weekend demand drop
    # Input samples: 'day_of_week': [3, 4, 5]
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # (Feature: hour_of_week)
    # Already present as 'wochenstunde', but we create a cyclical encoding for it
    # because linear encoding may not capture the weekly cyclical nature well
    # Using sine and cosine to encode weekly periodicity
    # Input samples: 'wochenstunde': [72, 73, 74]
    df['wochenstunde_sin'] = np.sin(2 * np.pi * df['wochenstunde'] / 168)
    df['wochenstunde_cos'] = np.cos(2 * np.pi * df['wochenstunde'] / 168)
    
    # (Feature: rolling_mean_6h)
    # 6-hour rolling mean of previous demand (verbrauch_vor_24h) to capture short-term trend persistence
    # Uses only past data (shift by 1 first to avoid leakage, then rolling window)
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0, ...]
    # We use shift(1) before rolling to avoid using current row's value
    df['verbrauch_vor_24h_shift1'] = df['verbrauch_vor_24h'].shift(1)
    df['rolling_mean_6h'] = df['verbrauch_vor_24h_shift1'].rolling(window=6, min_periods=1).mean()
    df.drop(columns=['verbrauch_vor_24h_shift1'], inplace=True)
    
    # (Feature: diff_24h)
    # Difference between current 24h-lag demand and previous 24h-lag demand (24h ago)
    # Captures trend changes (e.g., sudden temperature change affecting demand)
    # Computed as: verbrauch_vor_24h[t] - verbrauch_vor_24h[t-24]
    # To avoid leakage, we use shift(24) on the lag column itself
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, ..., 32864.0 (at t-24)]
    df['diff_24h'] = df['verbrauch_vor_24h'] - df['verbrauch_vor_24h'].shift(24)
    
    # (Feature: rolling_std_6h)
    # 6-hour rolling standard deviation of previous demand to capture volatility
    # Helps model sudden changes in consumption patterns (e.g., weather shocks)
    df['verbrauch_vor_24h_shift1_std'] = df['verbrauch_vor_24h'].shift(1)
    df['rolling_std_6h'] = df['verbrauch_vor_24h_shift1_std'].rolling(window=6, min_periods=1).std()
    df.drop(columns=['verbrauch_vor_24h_shift1_std'], inplace=True)
    
    # (Feature: lag_48h)
    # Demand 48 hours ago as an additional lag feature (complements 24h lag)
    # Captures bi-daily patterns and longer-term persistence
    # Input samples: 'verbrauch_vor_24h': [35036.0 (t-24), 33551.0 (t-48)]
    df['lag_48h'] = df['verbrauch_vor_24h'].shift(24)  # 24h lag of verbrauch_vor_24h = 48h ago
    
    # (Feature: hour_squared)
    # Quadratic term for hour_of_day to model non-linear daily patterns (e.g., U-shaped demand curve)
    df['hour_squared'] = df['hour_of_day'] ** 2
    
    return df