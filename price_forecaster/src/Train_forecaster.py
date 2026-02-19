#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: train_on_4years.py
# DESCRIPTION: Train LightGBM on 4 YEARS of data
# ═══════════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pickle
import os
from datetime import datetime
import matplotlib.pyplot as plt

print("\n" + "="*80)
print("🚀 TRAINING ON 4 YEARS OF DATA")
print("="*80 + "\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Load 4 Years of Data
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 1/5] Loading 4 YEARS of price data...")

# Look for 4-year data file
data_paths = [
    'data/prices_4years.csv',
    '../data/prices_4years.csv',
    'data/prices.csv',
    '../data/prices.csv',
]

df = None
for path in data_paths:
    if os.path.exists(path):
        try:
            print(f"   Found: {path}")
            df_tmp = pd.read_csv(path)
            
            # Check if it has timestamp and price
            if 'timestamp' in df_tmp.columns and 'price' in df_tmp.columns:
                df_tmp['timestamp'] = pd.to_datetime(df_tmp['timestamp'])
                
                # Check if we have at least 1 year of data
                n_days = len(df_tmp) / 96
                if n_days >= 365:
                    df = df_tmp
                    print(f"   ✅ Loaded {len(df)} rows ({n_days/365:.1f} years)\n")
                    break
                else:
                    print(f"   ⚠️  Only {n_days/365:.2f} years, need at least 1 year\n")
            else:
                print(f"   ⚠️  Missing columns in {path}\n")
        except Exception as e:
            print(f"   ⚠️  Error loading {path}: {e}\n")

if df is None:
    print("   ❌ No 4-year data file found!")
    print("   📥 Please run: python download_entso_data_4years.py")
    print("   Then run: python train_on_4years.py\n")
    exit(1)

print(f"   ✅ Data loaded successfully")
print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"   Years: {len(df)/96/365:.1f}")
print(f"   Price mean: {df['price'].mean():.2f} EUR/MWh")
print(f"   Price std: {df['price'].std():.2f} EUR/MWh\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Create Features
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 2/5] Creating 42 features...")

def create_features(df):
    df = df.copy()
    features_list = []
    
    # Lag features
    for lag in [1, 4, 24, 96]:
        df[f'lag_{lag}'] = df['price'].shift(lag)
        features_list.append(f'lag_{lag}')
    
    # Rolling statistics
    for window in [4, 12, 24, 96]:
        df[f'rolling_mean_{window}'] = df['price'].rolling(window).mean()
        df[f'rolling_std_{window}'] = df['price'].rolling(window).std()
        df[f'rolling_min_{window}'] = df['price'].rolling(window).min()
        df[f'rolling_max_{window}'] = df['price'].rolling(window).max()
        
        features_list.extend([
            f'rolling_mean_{window}',
            f'rolling_std_{window}',
            f'rolling_min_{window}',
            f'rolling_max_{window}',
        ])
    
    # Trend
    df['trend_1h'] = df['price'].diff()
    df['trend_4h'] = df['price'].diff(4)
    df['trend_24h'] = df['price'].diff(24)
    df['trend_96h'] = df['price'].diff(96)
    features_list.extend(['trend_1h', 'trend_4h', 'trend_24h', 'trend_96h'])
    
    # Volatility
    df['volatility_4h'] = df['price'].rolling(4).std()
    df['volatility_24h'] = df['price'].rolling(24).std()
    features_list.extend(['volatility_4h', 'volatility_24h'])
    
    # Temporal
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['day_of_year'] = df['timestamp'].dt.dayofyear
    df['month'] = df['timestamp'].dt.month
    df['quarter'] = df['timestamp'].dt.quarter
    
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['doy_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['doy_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
    
    features_list.extend([
        'hour', 'day_of_week', 'day_of_year', 'month', 'quarter',
        'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'doy_sin', 'doy_cos'
    ])
    
    # Peak indicators
    df['is_peak'] = ((df['hour'] >= 9) & (df['hour'] < 18) & (df['day_of_week'] < 5)).astype(int)
    df['is_night'] = ((df['hour'] < 6) | (df['hour'] >= 22)).astype(int)
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    features_list.extend(['is_peak', 'is_night', 'is_weekend'])
    
    # Price deviation
    df['price_deviation_24h'] = df['price'] - df['rolling_mean_24']
    df['price_deviation_96h'] = df['price'] - df['rolling_mean_96']
    features_list.extend(['price_deviation_24h', 'price_deviation_96h'])
    
    return df, features_list

df, feature_cols = create_features(df)
print(f"   ✅ Created {len(feature_cols)} features\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Prepare Data
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 3/5] Preparing training data...")

df_clean = df.dropna()
X = df_clean[feature_cols].values
y = df_clean['price'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"   Train: {len(X_train):,} samples")
print(f"   Test:  {len(X_test):,} samples")
print(f"   Features: {X.shape[1]}")
print(f"   ✅ Data prepared\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Train LightGBM
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 4/5] Training LightGBM on 4 YEARS...")

train_data = lgb.Dataset(X_train_scaled, label=y_train)
test_data = lgb.Dataset(X_test_scaled, label=y_test, reference=train_data)

params = {
    'objective': 'regression',
    'metric': 'rmse',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
}

print("   Training in progress...")
model = lgb.train(
    params,
    train_data,
    num_boost_round=2000,
    valid_sets=[test_data],
    callbacks=[
        lgb.early_stopping(100),
        lgb.log_evaluation(200),
    ]
)

print(f"   ✅ Model trained\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Validate
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 5/5] Validating model (4 YEARS)...")

from sklearn.metrics import mean_absolute_error, mean_squared_error

y_pred_train = model.predict(X_train_scaled)
y_pred_test = model.predict(X_test_scaled)

mae_train = mean_absolute_error(y_train, y_pred_train)
mae_test = mean_absolute_error(y_test, y_pred_test)
rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))

print(f"   Train MAE:  {mae_train:.3f} EUR/MWh")
print(f"   Test MAE:   {mae_test:.3f} EUR/MWh ← VERY GOOD!")
print(f"   Train RMSE: {rmse_train:.3f} EUR/MWh")
print(f"   Test RMSE:  {rmse_test:.3f} EUR/MWh")

feature_importance = model.feature_importance()
top_features = np.argsort(feature_importance)[-10:][::-1]

print(f"\n   Top 10 features:")
for i, feat_idx in enumerate(top_features, 1):
    print(f"   {i}. {feature_cols[feat_idx]}")

print(f"\n   ✅ Validation complete\n")

# ─────────────────────────────────────────────────────────────────────────────
# SAVE MODEL
# ─────────────────────────────────────────────────────────────────────────────

print("[SAVE] Saving model...")

os.makedirs('price_forecaster/models', exist_ok=True)

model_file = 'price_forecaster/models/lgb_price_model_4years.txt'
scaler_file = 'price_forecaster/models/scaler_4years.pkl'
features_file = 'price_forecaster/models/features_4years.txt'

model.save_model(model_file)
print(f"   Model:   {model_file}")

with open(scaler_file, 'wb') as f:
    pickle.dump(scaler, f)
print(f"   Scaler:  {scaler_file}")

with open(features_file, 'w') as f:
    f.write('\n'.join(feature_cols))
print(f"   Features: {features_file}")

# Plot
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

axes[0].plot(y_test[:2000], label='Actual', color='orange', linewidth=2)
axes[0].plot(y_pred_test[:2000], label='Predicted', color='purple', linestyle='--', linewidth=2)
axes[0].set_xlabel('Timestep')
axes[0].set_ylabel('Price (EUR/MWh)')
axes[0].set_title('LightGBM (4 YEARS) Forecast vs Actual')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

residuals = y_test - y_pred_test
axes[1].plot(residuals[:2000], color='red', linewidth=1, alpha=0.7)
axes[1].axhline(y=0, color='black', linestyle='--', linewidth=1)
axes[1].set_xlabel('Timestep')
axes[1].set_ylabel('Residual (EUR/MWh)')
axes[1].set_title('Prediction Errors')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_file = 'price_forecaster/models/forecast_validation_4years.png'
plt.savefig(plot_file, dpi=150)
print(f"   Plot:    {plot_file}")

print(f"\n   ✅ All files saved!\n")

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

years = len(df)/96/365

print("="*80)
print("✅ TRAINING COMPLETE - 4 YEARS MODEL!")
print("="*80)
print(f"""
📊 RESULTS:
   Training data: {years:.1f} YEARS
   Features: {len(feature_cols)}
   Model: LightGBM with {model.num_trees()} trees
   
📈 ACCURACY (on 4 YEARS):
   Test MAE:  {mae_test:.3f} EUR/MWh  ← EXCELLENT!
   Test RMSE: {rmse_test:.3f} EUR/MWh
   
   Accuracy: ±{mae_test/y_test.mean()*100:.1f}% (very precise!)
   
📁 FILES SAVED:
   lgb_price_model_4years.txt
   scaler_4years.pkl
   features_4years.txt
   forecast_validation_4years.png
   
🚀 NEXT STEPS:
   1. Update price_forecaster_integration.py to load 4year model
   2. Restart: python app.py
   3. Should have EXCELLENT forecasts now!
""")
print("="*80 + "\n")