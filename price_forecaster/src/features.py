"""Feature Engineering for Price Forecasting"""

import pandas as pd
import numpy as np
from datetime import datetime


class FeatureEngineering:
    """Create features for LightGBM price model"""
    
    def __init__(self):
        self.feature_cols = None
    
    def create_features(self, df):
        """Create features from raw price data (15-min resolution)"""
        
        df = df.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # ✅ NETTOYER LES DONNÉES D'ABORD
        # Supprimer prix négatifs ou absurdes
        df = df[(df['price'] > 0) & (df['price'] < 500)]
        
        # Supprimer NaN
        df = df.dropna(subset=['price'])
        
        # Remplir les trous
        df['price'] = df['price'].interpolate(method='linear', limit_direction='both')
        
        if len(df) == 0:
            return pd.DataFrame()
        
        # ─────────────────────────────────────────
        # 1. TEMPORAL FEATURES
        # ─────────────────────────────────────────
        
        df['hour'] = df['timestamp'].dt.hour
        df['minute'] = df['timestamp'].dt.minute
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['day_of_month'] = df['timestamp'].dt.day
        df['month'] = df['timestamp'].dt.month
        df['quarter'] = df['timestamp'].dt.quarter
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Cyclic encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
        df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # ─────────────────────────────────────────
        # 2. LAG FEATURES
        # ─────────────────────────────────────────
        
        for lag in [1, 4, 8, 16, 32, 96, 192]:
            df[f'price_lag_{lag}'] = df['price'].shift(lag)
        
        # ─────────────────────────────────────────
        # 3. ROLLING STATISTICS
        # ─────────────────────────────────────────
        
        for window in [12, 48, 96, 288]:
            df[f'price_rolling_mean_{window}'] = df['price'].rolling(window).mean()
            df[f'price_rolling_std_{window}'] = df['price'].rolling(window).std()
            df[f'price_rolling_min_{window}'] = df['price'].rolling(window).min()
            df[f'price_rolling_max_{window}'] = df['price'].rolling(window).max()
        
        # ─────────────────────────────────────────
        # 4. DIFF FEATURES
        # ─────────────────────────────────────────
        
        df['price_diff_1'] = df['price'].diff(1)
        df['price_diff_4'] = df['price'].diff(4)
        df['price_diff_96'] = df['price'].diff(96)
        df['price_pct_change_1'] = df['price'].pct_change(1) * 100
        df['price_pct_change_96'] = df['price'].pct_change(96) * 100
        
        # ─────────────────────────────────────────
        # 5. VOLATILITY FEATURES
        # ─────────────────────────────────────────
        
        df['price_volatility_1h'] = df['price_diff_1'].rolling(4).std()
        df['price_volatility_24h'] = df['price_diff_1'].rolling(96).std()
        
        # ─────────────────────────────────────────
        # 6. INTERACTION FEATURES
        # ─────────────────────────────────────────
        
        df['price_lag_1_x_hour'] = df['price_lag_1'] * df['hour']
        df['price_lag_96_x_day'] = df['price_lag_96'] * df['day_of_week']
        
        # ─────────────────────────────────────────
        # ✅ NETTOYER APRÈS FEATURE ENGINEERING
        # ─────────────────────────────────────────
        
        df = df.bfill().ffill()  # ← Nouvelle syntaxe!

        # Encore des NaN? Remplir avec la moyenne
        for col in df.columns:
            if df[col].isna().any():
                df[col].fillna(df[col].mean(), inplace=True)

        # Dernière option: remplacer infinies
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()

        if len(df) == 0:
            print(f"    [WARNING] No valid rows after feature engineering!")
            return pd.DataFrame()

        self.feature_cols = [col for col in df.columns 
                            if col not in ['timestamp', 'price']]

        return df
    
    def get_feature_names(self):
        """Get list of feature column names"""
        return self.feature_cols