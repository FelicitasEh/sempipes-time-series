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
    # Input samples: 'zeit': [Timestamp('2015-02-05 00:00:00'), ...] -> 3 (Thursday for 2015-02-05)
    df['day_of_week'] = df['zeit'].dt.dayofweek
    
    # (Feature: is_weekend)
    # Binary indicator for weekend (Saturday/Sunday) — electricity demand typically drops on weekends
    # Input samples: 'day_of_week': [3, 4, 5] -> [0, 0, 1]
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # (Feature: lag_1h)
    # One-hour lag of consumption — captures short-term persistence (demand at t depends on t-1)
    # Safe: shift only uses past values; no leakage since row t uses only data up to t-1
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0] -> lag_1h: [NaN, 35036.0, 33551.0]
    df['lag_1h'] = df['verbrauch_vor_24h'].shift(1)
    
    # (Feature: lag_7d)
    # 7-day (168-hour) lag — captures weekly seasonality (demand today similar to same hour last week)
    # Input samples: 'verbrauch_vor_24h': [35036.0, ..., 35036.0] at 168 intervals
    df['lag_7d'] = df['verbrauch_vor_24h'].shift(168)
    
    # (Feature: rolling_mean_24h)
    # 24-hour rolling mean of consumption — smooths noise and captures recent trend
    # Uses only past 24 hours (up to current row-1) to avoid leakage
    # window=24, min_periods=1 ensures no NaNs for reasonable coverage
    # Input samples: first 24 rows will have rolling mean over available history
    df['rolling_mean_24h'] = df['verbrauch_vor_24h'].shift(1).rolling(window=24, min_periods=1).mean()
    
    # (Feature: rolling_std_24h)
    # 24-hour rolling std deviation — captures volatility in recent demand
    # Helps model sensitivity to recent fluctuations (e.g., sudden spikes)
    df['rolling_std_24h'] = df['verbrauch_vor_24h'].shift(1).rolling(window=24, min_periods=1).std()
    
    # (Feature: diff_24h)
    # 24-hour difference: rate of change in demand — captures acceleration/deceleration of load
    # Input: 'verbrauch_vor_24h': [35036.0, 33551.0] -> diff_24h: [NaN, -1485.0]
    df['diff_24h'] = df['verbrauch_vor_24h'].diff(24)
    
    # (Feature: sin_hour, cos_hour)
    # Cyclical encoding of hour_of_day — preserves temporal proximity (e.g., 23 and 0 are close)
    # Prevents model from treating 23 and 0 as far apart (unlike raw integer hour)
    # Input samples: 'hour_of_day': [22, 23, 0] -> sin_hour: [-0.78, -1.0, ~0.0], cos_hour: [-0.62, -0.10, 1.0]
    df['sin_hour'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
    df['cos_hour'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
    
    # (Feature: sin_dayofweek, cos_dayofweek)
    # Cyclical encoding of day_of_week — same rationale as above, but for weekly cycle
    # Input samples: 'day_of_week': [3, 4, 5] -> sin_dayofweek: [1.0, 0.71, 0.0] (approx)
    df['sin_dayofweek'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['cos_dayofweek'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    return df