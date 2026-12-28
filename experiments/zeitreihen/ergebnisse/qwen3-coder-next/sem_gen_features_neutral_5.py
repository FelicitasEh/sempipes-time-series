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
    
    # (Weekend flag) - Binary feature for weekends (Saturday=5, Sunday=6)
    # Input samples: 'day_of_week': [4, 5, 6] -> [False, True, True]
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # (Hour of week) is already present as 'wochenstunde', but we can derive a more granular weekly pattern:
    # (Circular encoding of hour_of_week to capture continuity at week boundaries)
    # Use sin/cos to encode cyclical nature of week (0 and 167 are adjacent)
    # Input samples: 'wochenstunde': [72, 73, 74] -> sin(2π*72/168), cos(2π*72/168)
    df['wochenstunde_sin'] = np.sin(2 * np.pi * df['wochenstunde'] / 168)
    df['wochenstunde_cos'] = np.cos(2 * np.pi * df['wochenstunde'] / 168)
    
    # --- Lag Features (capture recent history) ---
    
    # (Demand 48h ago) - Captures weekly persistence beyond 24h (e.g., same hour next week)
    # Since data is sorted by time and hourly, we can use shift(48) for 48-hour lag
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, ...] -> shift 2 rows back
    df['verbrauch_vor_48h'] = df['verbrauch_vor_24h'].shift(2)
    
    # (Demand 168h ago = 1 week ago) - Captures strong weekly seasonality
    # Input samples: shift 168 rows back
    df['verbrauch_vor_168h'] = df['verbrauch_vor_24h'].shift(7 * 24)
    
    # --- Rolling Window Features (capture recent trend and volatility) ---
    
    # (Rolling mean over last 24h) - Smooths short-term noise, captures recent trend
    # Input samples: window of 24 values of 'verbrauch_vor_24h' (which is lag-1)
    # Note: We use 'verbrauch_vor_24h' as proxy for actual demand to avoid leakage (it's demand at t-1)
    df['demand_rolling_mean_24h'] = df['verbrauch_vor_24h'].shift(1).rolling(window=24, min_periods=1).mean()
    
    # (Rolling std over last 24h) - Captures recent demand volatility (e.g., sudden spikes)
    df['demand_rolling_std_24h'] = df['verbrauch_vor_24h'].shift(1).rolling(window=24, min_periods=1).std()
    
    # (Difference from 24h ago) - Direct measure of recent change (trend direction)
    # Input samples: verbrauch_vor_24h[1] - verbrauch_vor_24h[0]
    df['demand_diff_24h'] = df['verbrauch_vor_24h'].diff(1)
    
    # Fill NaNs introduced by lag/rolling operations
    df = df.fillna(method='bfill').fillna(method='ffill').fillna(0)
    
    return df