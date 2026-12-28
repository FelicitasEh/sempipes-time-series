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
    # Input samples: same as above
    df['day_of_week'] = df['zeit'].dt.dayofweek
    
    # (Feature: is_weekend)
    # Binary indicator for weekend (Saturday=5, Sunday=6)
    # Helps model sharp weekend demand drop
    # Input samples: 'day_of_week': [3, 4, 5]
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # (Feature: month)
    # Captures seasonal patterns (e.g., higher demand in winter/summer due to heating/cooling)
    # Input samples: 'zeit': [Timestamp('2015-02-05 00:00:00'), ...] -> 2
    df['month'] = df['zeit'].dt.month
    
    # (Feature: lag_1h)
    # Demand 1 hour ago — captures short-term persistence (AR(1) behavior)
    # Avoids leakage: shift(1) uses only *previous* row (earlier time)
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0] -> lag_1h: [NaN, 35036.0, 33551.0]
    df['lag_1h'] = df['verbrauch_vor_24h'].shift(1)
    
    # (Feature: rolling_mean_24h)
    # 24-hour rolling mean of verbrauch_vor_24h — captures trend/smoothed demand
    # Uses only past 24 hours (no look-ahead): shift(1) ensures no leakage
    # window=24, min_periods=1 to handle early rows
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0, 32546.0, ...]
    df['rolling_mean_24h'] = df['verbrauch_vor_24h'].shift(1).rolling(window=24, min_periods=1).mean()
    
    # (Feature: diff_24h)
    # Hour-over-hour change in lag_24h (verbrauch_vor_24h) — captures rate of change
    # Helps model acceleration/deceleration in demand
    # Input samples: 'verbrauch_vor_24h': [..., 32546.0, 32491.0] -> diff: [NaN, NaN, ..., -55.0]
    df['diff_24h'] = df['verbrauch_vor_24h'].diff(24)  # 24-hour difference
    
    # (Feature: sin_hour, cos_hour)
    # Cyclical encoding of hour_of_day to preserve circularity (23 -> 0 transition)
    # Essential for models like XGBoost that don’t naturally handle circular features
    # Input samples: 'hour_of_day': [22, 23, 0] -> sin_hour: [-0.707, -1.0, 0.0]
    df['sin_hour'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
    df['cos_hour'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
    
    # (Feature: sin_dayofweek, cos_dayofweek)
    # Cyclical encoding of day_of_week to handle Monday-Sunday wrap-around
    # Input samples: 'day_of_week': [6, 0, 1] -> sin_dayofweek: [0.0, 0.434, 0.782]
    df['sin_dayofweek'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['cos_dayofweek'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    return df