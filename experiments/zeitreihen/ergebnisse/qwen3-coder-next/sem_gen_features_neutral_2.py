import pandas as pd
import numpy as np

def _sem_gen_features(df):
    """
    Generate time-based, lag, and rolling window features for hourly electricity demand forecasting.
    The dataset is hourly, sorted by 'zeit', with 'verbrauch_vor_24h' (demand 24h prior) and 'wochenstunde' (hour of week).
    These features capture temporal patterns (daily/weekly cycles), recent history, and short-term trends.
    """
    
    # Create a copy to avoid modifying the original DataFrame
    df = df.copy()
    
    # Ensure 'zeit' is datetime
    df['zeit'] = pd.to_datetime(df['zeit'])
    
    # --- Calendar Features (capture seasonal and weekly patterns) ---
    
    # (Hour of day) - Captures daily demand cycles (e.g., morning/evening peaks)
    # Input samples: 'zeit': [Timestamp('2015-02-05 00:00:00'), Timestamp('2015-02-05 01:00:00'), ...]
    df['hour_of_day'] = df['zeit'].dt.hour
    
    # (Day of week: 0=Monday, 6=Sunday) - Captures weekly demand pattern (e.g., lower on weekends)
    # Input samples: 'zeit': [Timestamp('2015-02-05 00:00:00'), ...] -> 0 (Thursday)
    df['day_of_week'] = df['zeit'].dt.dayofweek
    
    # (Is weekend?) - Binary flag for weekend (Saturday/Sunday), where demand typically drops
    # Input samples: 'day_of_week': [3, 4, 5] -> [False, False, True]
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # (Hour bucket: night/morning/afternoon/evening) - Aggregates hourly patterns into meaningful segments
    # 0-5: night, 6-11: morning, 12-17: afternoon, 18-23: evening
    # Input samples: 'hour_of_day': [0, 1, 2] -> 0 (night)
    df['hour_bucket'] = pd.cut(df['hour_of_day'], bins=[-1, 5, 11, 17, 23], labels=[0, 1, 2, 3]).astype(int)
    
    # --- Lag Features (capture recent history) ---
    
    # (Verbrauch 48h ago) - Captures longer-term memory (e.g., multi-day patterns)
    # Since data is hourly, lag 48 = 2 days ago
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0] -> lag 48h: [NaN, NaN, 32864.0] (shifted)
    df['verbrauch_vor_48h'] = df['verbrauch_vor_24h'].shift(24)  # 24 hours * 2 days = 48h shift
    
    # (Verbrauch 168h ago = 1 week ago) - Captures weekly seasonality directly
    # Input samples: 'verbrauch_vor_24h': [35036.0, ..., ...] -> lag 168h: [NaN, ..., 35036.0] (shifted by 168)
    df['verbrauch_vor_168h'] = df['verbrauch_vor_24h'].shift(168)  # 1 week ago
    
    # --- Rolling Window Features (capture recent trend and volatility) ---
    
    # (24h rolling mean of verbrauch_vor_24h) - Smoothed demand over last day (removes noise, captures trend)
    # Window size = 24 (1 day), center=False (left-aligned), min_periods=1 to avoid NaNs early on
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0, ...] -> rolling mean: [35036.0, 34293.5, 33817.0, ...]
    df['verbrauch_24h_rolling_mean'] = df['verbrauch_vor_24h'].shift(1).rolling(window=24, min_periods=1).mean()
    
    # (24h rolling std of verbrauch_vor_24h) - Volatility over last day (high volatility may indicate instability)
    # Input samples: same as above -> rolling std: [0.0, 792.5, 1035.6, ...]
    df['verbrauch_24h_rolling_std'] = df['verbrauch_vor_24h'].shift(1).rolling(window=24, min_periods=1).std().fillna(0.0)
    
    # (Difference between current and 24h ago demand) - Short-term change (momentum indicator)
    # Helps model acceleration/deceleration in demand
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0] -> diff: [NaN, -1485.0, -687.0]
    df['verbrauch_diff_24h'] = df['verbrauch_vor_24h'] - df['verbrauch_vor_24h'].shift(1)
    
    # (Verbrauch_vor_24h normalized by 24h rolling mean) - Relative position to recent average (z-score like)
    # Helps model deviation from recent trend (e.g., sudden spike/drop)
    # Avoid division by zero: use max(1e-6, rolling_mean)
    df['verbrauch_relative_to_mean'] = df['verbrauch_vor_24h'] / (df['verbrauch_24h_rolling_mean'] + 1e-6)
    
    return df