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
    # Input samples: 'zeit': [Timestamp('2015-02-05 00:00:00'), Timestamp('2015-02-05 01:00:00'), Timestamp('2015-02-05 02:00:00')]
    df['tag_der_woche'] = df['zeit'].dt.dayofweek
    
    # (Is weekend? 1 if Sat/Sun, else 0) - Direct weekend indicator for binary classification
    # Input samples: 'tag_der_woche': [3, 4, 5] -> [0, 0, 1]
    df['ist_weekend'] = (df['tag_der_woche'] >= 5).astype(int)
    
    # (Is business hours? 8-18) - Captures workday activity peaks
    # Input samples: 'stunde_tages': [7, 12, 19] -> [0, 1, 0]
    df['ist_geschaeftsstunde'] = ((df['stunde_tages'] >= 8) & (df['stunde_tages'] <= 18)).astype(int)
    
    # --- Lag Features (capture recent history) ---
    
    # (verbrauch_vor_48h): demand 48 hours ago (for weekly cycle + trend)
    # Derived from current 'verbrauch_vor_24h' (which is t-24h), so t-48h is df['verbrauch_vor_24h'].shift(1)
    # Note: This assumes no NaNs in input (as per NaN-freq [0%]), so shift is safe
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0] -> [NaN, 35036.0, 33551.0]
    df['verbrauch_vor_48h'] = df['verbrauch_vor_24h'].shift(1)
    
    # (verbrauch_vor_168h = 1 week ago): Strong weekly pattern (same hour last week)
    # t-168h = df['verbrauch_vor_24h'].shift(7*24) but more efficiently: shift(168)
    # Since we have 'verbrauch_vor_24h' at t-24, t-168h is shift(168-24)=shift(144) steps back
    # However, safer to compute directly from lag: verbrauch_vor_168h = current demand at t-168
    # But we only have verbrauch_vor_24h (t-24), so verbrauch_vor_168h = verbrauch_vor_24h.shift(144)
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0] -> 144 shifts back (approx. 6 days earlier)
    df['verbrauch_vor_168h'] = df['verbrauch_vor_24h'].shift(144)
    
    # --- Rolling Window Features (capture recent trend and volatility) ---
    
    # (rolling_mean_24h): 24-hour rolling mean of verbrauch_vor_24h (smoothed recent history)
    # Captures trend over past day (e.g., gradual increase before peak demand)
    # Window size = 24 (hours), center=False (left-aligned), min_periods=1 to avoid NaNs early on
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0] -> [35036.0, 34293.5, 33817.0]
    df['rolling_mean_24h'] = df['verbrauch_vor_24h'].rolling(window=24, min_periods=1).mean()
    
    # (rolling_std_24h): 24-hour rolling std of verbrauch_vor_24h (volatility proxy)
    # High volatility may indicate uncertain demand (e.g., during weather transitions)
    # Input samples: same as above -> [0.0, 1042.5, 1096.2]
    df['rolling_std_24h'] = df['verbrauch_vor_24h'].rolling(window=24, min_periods=1).std().fillna(0)
    
    # (diff_24h): 24-hour change in demand (momentum indicator)
    # Helps model acceleration/deceleration of demand changes
    # diff_24h = verbrauch_vor_24h(t) - verbrauch_vor_24h(t-1) = (demand at t-24) - (demand at t-48)
    # But we have verbrauch_vor_24h (t-24) and verbrauch_vor_48h (t-48), so diff = verbrauch_vor_24h - verbrauch_vor_48h
    # Input samples: 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0], 'verbrauch_vor_48h': [NaN, 35036.0, 33551.0]
    # -> [NaN, -1485.0, -687.0]
    df['diff_24h'] = df['verbrauch_vor_24h'] - df['verbrauch_vor_48h']
    
    # --- Interaction Features (combine temporal and recent history) ---
    
    # (wochenstunde * verbrauch_vor_24h): Interaction to capture hour-of-week-specific baseline demand
    # (e.g., same hour on Monday vs. Sunday may have different demand levels)
    # Input samples: 'wochenstunde': [72, 73, 74], 'verbrauch_vor_24h': [35036.0, 33551.0, 32864.0]
    # -> [2522592.0, 2449223.0, 2421936.0]
    df['wochenstunde_x_verbrauch'] = df['wochenstunde'] * df['verbrauch_vor_24h']
    
    return df