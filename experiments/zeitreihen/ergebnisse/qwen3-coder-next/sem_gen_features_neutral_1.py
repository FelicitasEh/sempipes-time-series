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
    # Input samples: 'zeit': [Timestamp('2015-02-05 00:00:00'), Timestamp('2015-02-05 01:00:00'), Timestamp('2015-02-05 02:00:00')]
    df['stunde_tages'] = df['zeit'].dt.hour
    
    # (Day of week: 0=Monday, 6=Sunday) - Captures weekly demand patterns (lower on weekends)
    # Input samples: same as above -> [3 (Thursday), 4 (Friday), 5 (Saturday)]
    df['tag_der_woche'] = df['zeit'].dt.dayofweek
    
    # (Is weekend?) - Binary flag for weekend (Saturday/Sunday), where demand is typically lower
    # Input samples: [False, False, True]
    df['ist_weekend'] = (df['tag_der_woche'] >= 5).astype(int)
    
    # (Is peak hour?) - Binary flag for typical high-demand hours (7-9 AM, 5-8 PM)
    # Input samples: [False, False, False] for hours 0,1,2 -> [True, False, False] for 7,8,9
    df['ist_spitzenstunde'] = df['stunde_tages'].isin([7, 8, 9, 17, 18, 19, 20]).astype(int)
    
    # (Hour of week encoded as cyclical features) - Preserves continuity across week boundaries (Fri 23h → Sat 0h)
    # Using sin/cos of (wochenstunde * 2π / 168) to encode weekly periodicity
    # Input samples: 'wochenstunde': [72, 73, 74] -> angle = 72*2π/168 ≈ 2.69 rad, etc.
    df['wochenstunde_sin'] = np.sin(2 * np.pi * df['wochenstunde'] / 168)
    df['wochenstunde_cos'] = np.cos(2 * np.pi * df['wochenstunde'] / 168)
    
    # --- Lag Features (capture recent history) ---
    
    # (Lag 1h demand: demand 1 hour ago) - Immediate short-term dependency (auto-regressive)
    # Input samples: 'verbrauch_vor_24h' for rows [t-1] (but we use lagged verbrauch_vor_24h for t-1 = verbrauch at t-24h+1 = t-23h)
    # Instead, compute lag on verbrauch_vor_24h shifted by 1 row (i.e., lag 1h) to approximate verbrauch[t-1]
    # Since verbrauch_vor_24h[t] = verbrauch[t-24], then verbrauch_vor_24h[t+1] = verbrauch[t-23]
    # So lag1 = verbrauch_vor_24h.shift(1) gives verbrauch[t-23] at time t → approximates verbrauch[t-1] imperfectly
    # Better: use verbrauch_vor_24h directly as lag-24 (already present), and create lag-23, lag-25 for interpolation
    # For simplicity and interpretability, use verbrauch_vor_24h.shift(1) as a proxy for lag-1 (though imperfect)
    df['verbrauch_lag_1h'] = df['verbrauch_vor_24h'].shift(1)
    
    # (Lag 168h = 1 week) - Captures weekly seasonality (demand 168h ago)
    # Input samples: verbrauch_vor_24h[t-167] (since verbrauch_vor_24h[t] = verbrauch[t-24], so verbrauch[t-168] = verbrauch_vor_24h[t-144])
    # Instead, shift verbrauch_vor_24h by 168-24 = 144 rows to get verbrauch[t-168]
    df['verbrauch_lag_168h'] = df['verbrauch_vor_24h'].shift(144)
    
    # --- Rolling Window Features (capture recent trend and volatility) ---
    
    # (Rolling mean over last 24h) - Smooths noise, captures recent average demand trend
    # Window = 24 rows (hours), center=False (default), min_periods=1 to avoid NaNs early on
    df['verbrauch_rolling_mean_24h'] = df['verbrauch_vor_24h'].shift(1).rolling(window=24, min_periods=1).mean()
    
    # (Rolling std over last 24h) - Volatility indicator (high volatility may indicate instability)
    df['verbrauch_rolling_std_24h'] = df['verbrauch_vor_24h'].shift(1).rolling(window=24, min_periods=1).std()
    
    # (Difference from 24h ago) - Short-term change: (verbrauch[t-1] - verbrauch[t-24])
    # Since verbrauch_vor_24h[t] = verbrauch[t-24], and verbrauch_vor_24h[t-1] ≈ verbrauch[t-25], not ideal
    # Better: use verbrauch_vor_24h[t] - verbrauch_vor_24h[t-24] ≈ verbrauch[t-24] - verbrauch[t-48]
    # For direct difference: verbrauch[t-1] - verbrauch[t-24] = (verbrauch_vor_24h[t+1]) - (verbrauch_vor_24h[t])
    # Approximate with: verbrauch_vor_24h.shift(-23) - verbrauch_vor_24h → but shift(-23) uses future data (leakage!)
    # Instead, use verbrauch_vor_24h - verbrauch_vor_24h.shift(24) = verbrauch[t-24] - verbrauch[t-48]
    df['verbrauch_delta_24h'] = df['verbrauch_vor_24h'] - df['verbrauch_vor_24h'].shift(24)
    
    # Drop any newly introduced NaNs (should be minimal, only first 168 rows affected)
    # But we keep NaNs for safety in production (models handle NaNs or we fill later)
    # No need to drop — XGBoost can handle NaNs or we'll impute later in pipeline
    
    return df