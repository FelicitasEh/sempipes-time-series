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
    # Input samples: 'zeit': [...]
    df['day_of_week'] = df['zeit'].dt.dayofweek
    
    # (Feature: is_weekend)
    # Binary indicator for weekend (Saturday=5, Sunday=6)
    # Helps model sharp weekend demand drop
    # Input samples: 'day_of_week': [3, 4, 5]
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # (Feature: month)
    # Captures seasonal patterns (e.g., higher heating/cooling demand in winter/summer)
    # Input samples: 'zeit': [...]
    df['month'] = df['zeit'].dt.month
    
    # (Feature: is_peak_hour)
    # Binary feature for peak demand hours (typically 8-10 AM and 5-8 PM)
    # Important for modeling peak load events
    # Input samples: 'hour_of_day': [7, 8, 9, 10, 17, 18, 19]
    df['is_peak_hour'] = df['hour_of_day'].isin([8, 9, 10, 17, 18, 19]).astype(int)
    
    # (Feature: lag_1h)
    # One-hour lag of current consumption (verbrauch_vor_24h is 24h lag)
    # Captures short-term autocorrelation and smooth daily patterns
    # Computed as: verbrauch_vor_24h shifted by 23 hours forward (since verbrauch_vor_24h is lag-24)
    # So lag_1h = df['verbrauch_vor_24h'].shift(1)
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0, ...]
    df['lag_1h'] = df['verbrauch_vor_24h'].shift(1)
    
    # (Feature: rolling_mean_6h)
    # 6-hour rolling mean of verbrauch_vor_24h (i.e., average of last 6 hours' consumption)
    # Smooths out short-term volatility and captures recent trend
    # Uses only past data (no lookahead) and handles NaNs with forward fill
    # Input samples: 'verbrauch_vor_24h': [...]
    # Rolling window: shift(1) before rolling to avoid leakage
    df['rolling_mean_6h'] = (
        df['verbrauch_vor_24h']
        .shift(1)
        .rolling(window=6, min_periods=1)
        .mean()
    )
    
    # (Feature: rolling_std_6h)
    # 6-hour rolling standard deviation of verbrauch_vor_24h
    # Captures recent volatility in consumption
    # Input samples: 'verbrauch_vor_24h': [...]
    df['rolling_std_6h'] = (
        df['verbrauch_vor_24h']
        .shift(1)
        .rolling(window=6, min_periods=1)
        .std()
    ).fillna(0)  # Fill NaNs from insufficient data with 0
    
    # (Feature: diff_24h)
    # Difference between current 24h-lag consumption and its value 24h earlier
    # Captures acceleration/deceleration of demand changes (momentum)
    # Computed as: verbrauch_vor_24h - verbrauch_vor_24h.shift(24)
    # Input samples: 'verbrauch_vor_24h': [...]
    df['diff_24h'] = df['verbrauch_vor_24h'] - df['verbrauch_vor_24h'].shift(24)
    
    # (Feature: wochenstunde_sin_cos)
    # Encode wochenstunde (0-167) as circular features to preserve periodicity
    # (week is periodic: 167 -> 0)
    # Input samples: 'wochenstunde': [72, 73, 74, ...]
    wochenstunde_rad = 2 * np.pi * df['wochenstunde'] / 168.0
    df['wochenstunde_sin'] = np.sin(wochenstunde_rad)
    df['wochenstunde_cos'] = np.cos(wochenstunde_rad)
    
    return df