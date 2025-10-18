import pandas as pd

def time_features(df):
    dt = pd.to_datetime(df['transaction_time'], errors='coerce')
    out = df.copy()
    out['hour'] = dt.dt.hour
    out['dow'] = dt.dt.dayofweek
    out['day'] = dt.dt.day
    out['month'] = dt.dt.month
    out['is_weekend'] = (out['dow'] >= 5).astype(int)
    return out

def preprocess_data(df):
    df_processed = time_features(df)
    features = [c for c in df_processed.columns if c not in ['transaction_time']]
    return df_processed[features]