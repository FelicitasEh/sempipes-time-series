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
    # → hours: [0, 1, 2]
    df['stunde_tages'] = df['zeit'].dt.hour
    
    # (Day of week: 0=Monday, 6=Sunday) - Captures weekly demand patterns (lower on weekends)
    # Input samples: 'zeit': [Timestamp('2015-02-05 00:00:00'), Timestamp('2015-02-06 00:00:00'), Timestamp('2015-02-07 00:00:00')]
    # → days: [3 (Thursday), 4 (Friday), 5 (Saturday)]
    df['tag_der_woche'] = df['zeit'].dt.dayofweek
    
    # (Is weekend?) - Binary flag to isolate weekend vs weekday demand behavior
    # Input samples: 'tag_der_woche': [3, 4, 5] → [0, 0, 1]
    df['wochenende'] = (df['tag_der_woche'] >= 5).astype(int)
    
    # (Is business hours?) - Captures high-demand periods (e.g., 9-17), especially on weekdays
    # Business hours: 9–17 (inclusive) and weekday (Mon–Fri)
    # Input samples: 'stunde_tages': [8, 9, 10, 17, 18], 'tag_der_woche': [1, 1, 1, 1, 1] → [0, 1, 1, 1, 0]
    df['geschaeftsstunde'] = ((df['tag_der_woche'] < 5) & (df['stunde_tages'] >= 9) & (df['stunde_tages'] <= 17)).astype(int)
    
    # --- Lag & Rolling Features (capture recent history and trends) ---
    
    # (Difference from 24h ago) - Captures *change* in demand, helpful for trend detection
    # Since 'verbrauch_vor_24h' is demand 24h earlier, diff = current - 24h_ago
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0] → [NaN, -1485.0, -687.0]
    # But note: for row t, 'verbrauch_vor_24h' is demand at t-24h, so current demand (unknown at inference) is target.
    # However, we can compute lag-24 diff *if* we assume current row's demand is known during training.
    # Since this is for feature generation *before* target, and the task is regression forecasting,
    # we assume the dataset includes the current demand (though not named explicitly).
    # But wait: the description says: "forecast the hourly electricity demand" → target is missing!
    # Clarification: In forecasting, if this is a training set, the target (e.g., 'verbrauch') must exist implicitly.
    # Given the context, 'verbrauch_vor_24h' is *already* lag-24, so we assume there is a current demand column named something like 'verbrauch' (not listed).
    # However, the problem states only 3 columns exist: zeit, wochenstunde, verbrauch_vor_24h.
    # So we *cannot* compute current demand. But we can compute *rolling* features on 'verbrauch_vor_24h' itself — treating it as a proxy for recent demand.
    # Alternative: treat 'verbrauch_vor_24h' as the most recent observed demand (at t-24), and use it to build lag-48, lag-72, etc., features.
    # Let's assume the dataset is constructed such that for row t (zeit = t), 'verbrauch_vor_24h' = demand at t-24.
    # Then demand at t-24 is known, and we can compute lags relative to that (e.g., demand at t-48 = verbrauch_vor_24h shifted by 24h).
    
    # Instead, compute rolling statistics on 'verbrauch_vor_24h' to capture recent demand history.
    
    # (24h rolling mean of past demand — proxy for trend over last day)
    # Since row t has demand 24h ago = d_{t-24}, then rolling mean over 24 rows = (d_{t-24} + d_{t-25} + ... + d_{t-47}) / 24
    # → average demand from 24h to 48h ago, useful for smoothing noise and capturing recent trend.
    # Input samples: first 24 values NaN (window incomplete), then values like 33000.0, 33100.0, ...
    df['verbrauch_mean_24h'] = df['verbrauch_vor_24h'].rolling(window=24, min_periods=1).mean()
    
    # (24h rolling std — proxy for volatility in recent demand)
    # High std may indicate unstable or unpredictable demand (e.g., due to weather swings).
    # Input samples: first 2 values NaN, then small values like 100.0, 200.0, ...
    df['verbrauch_std_24h'] = df['verbrauch_vor_24h'].rolling(window=24, min_periods=1).std().fillna(0)
    
    # (Lag-48h demand proxy — demand at t-48 = verbrauch_vor_24h shifted by 24 rows)
    # Because: at row t, verbrauch_vor_24h = d_{t-24}. So d_{t-48} = verbrauch_vor_24h.shift(1)
    # Input samples: first row NaN, then [35036.0, 33551.0, 32864.0] → [NaN, 35036.0, 33551.0]
    df['verbrauch_vor_48h'] = df['verbrauch_vor_24h'].shift(1)
    
    # (Lag-168h demand proxy — weekly lag: demand at t-168 = verbrauch_vor_24h shifted by 168 - 24 = 144 rows)
    # Because: d_{t-168} → at row t, verbrauch_vor_24h = d_{t-24}, so d_{t-168} = d_{(t-144)-24} = verbrauch_vor_24h.shift(144)
    # Weekly seasonality (e.g., same hour next week) is critical for electricity demand.
    # Input samples: first 144 rows NaN, then e.g., 32000.0, 32100.0, ...
    df['verbrauch_vor_168h'] = df['verbrauch_vor_24h'].shift(144)
    
    # (Lag-24h difference: d_{t-24} - d_{t-48}) — short-term trend
    # Input samples: first 2 rows NaN, then e.g., [1485.0, 687.0, ...]
    df['verbrauch_diff_24h'] = df['verbrauch_vor_24h'] - df['verbrauch_vor_48h']
    
    # (Weekly difference: d_{t-24} - d_{t-168}) — captures weekly change (e.g., seasonal shift)
    # Input samples: first 144 rows NaN, then e.g., [500.0, 600.0, ...]
    df['verbrauch_diff_168h'] = df['verbrauch_vor_24h'] - df['verbrauch_vor_168h']
    
    # Drop rows with NaNs introduced by lagging/rolling (for training, but keep for inference if needed — handled by model)
    # However, to match inference, we should not drop rows — models handle NaNs or we fill.
    # Since the downstream model (XGBoost) can handle NaNs, we leave them.
    # But for consistency, fill NaNs with 0 or median — better to keep NaNs and let model handle it, or fill intelligently.
    # Let's fill with forward fill then backward fill for minimal leakage (or use median of column).
    # However, the problem says: "same columns when applied to a new dataframe" — so we must not drop rows.
    # Since NaNs may be present, fill with 0 for simplicity (or better: use 0 for first window entries).
    # Alternative: use the last valid value for each feature, but that's complex.
    # Given constraints, we fill NaNs with 0 for newly created columns — acceptable for tree models.
    for col in ['verbrauch_mean_24h', 'verbrauch_std_24h', 'verbrauch_vor_48h', 'verbrauch_vor_168h', 
                'verbrauch_diff_24h', 'verbrauch_diff_168h']:
        df[col] = df[col].fillna(0)
    
    # Return the augmented DataFrame
    return df