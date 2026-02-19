#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: test_model_4years.py
# DESCRIPTION: Test le modèle 4 ans et affiche les prédictions pour 24h
# ═══════════════════════════════════════════════════════════════════════════════

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("\n" + "="*80)
print("🧪 TESTING LightGBM 4-YEAR MODEL")
print("="*80 + "\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Load test data (réaliste)
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 1/4] Loading test data...")

# Créer 96 valeurs de prix réalistes (une journée)
np.random.seed(42)

prices_test = np.array([
    114.2, 114.5, 114.8, 115.1,  # 00:00-01:00
    115.3, 115.5, 115.7, 115.9,  # 01:00-02:00
    116.1, 116.3, 116.5, 116.7,  # 02:00-03:00
    116.9, 117.1, 117.3, 117.4,  # 03:00-04:00
    117.5, 117.6, 117.7, 117.8,  # 04:00-05:00
    117.8, 117.7, 117.5, 117.3,  # 05:00-06:00
    117.1, 116.9, 116.7, 116.5,  # 06:00-07:00
    116.3, 116.1, 115.9, 115.7,  # 07:00-08:00
    115.5, 115.3, 115.1, 114.9,  # 08:00-09:00
    114.7, 114.5, 114.3, 114.1,  # 09:00-10:00
    113.9, 113.7, 113.5, 113.3,  # 10:00-11:00
    113.2, 113.3, 113.5, 113.7,  # 11:00-12:00
    113.9, 114.1, 114.3, 114.5,  # 12:00-13:00
    114.7, 114.9, 115.1, 115.3,  # 13:00-14:00
    115.4, 115.5, 115.6, 115.7,  # 14:00-15:00
    115.8, 115.9, 116.0, 116.0,  # 15:00-16:00
    115.9, 115.8, 115.7, 115.5,  # 16:00-17:00
    115.3, 115.1, 114.9, 114.7,  # 17:00-18:00
    114.5, 114.3, 114.1, 113.9,  # 18:00-19:00
    113.7, 113.5, 113.3, 113.1,  # 19:00-20:00
    112.9, 112.7, 112.5, 112.3,  # 20:00-21:00
    112.1, 111.9, 111.7, 111.5,  # 21:00-22:00
    111.3, 111.1, 110.9, 110.7,  # 22:00-23:00
    110.5, 110.3, 110.1, 109.9,  # 23:00-24:00
])

# Créer le DataFrame avec TOUTES les colonnes temporelles
timestamps = pd.date_range(start='2026-01-20', periods=96, freq='15min')

df_test = pd.DataFrame({
    'timestamp': timestamps,
    'price': prices_test
})

# ✅ AJOUTER TOUTES LES COLONNES TEMPORELLES!
df_test['hour'] = df_test['timestamp'].dt.hour
df_test['day_of_week'] = df_test['timestamp'].dt.dayofweek  # 0 = lundi
df_test['day_of_year'] = df_test['timestamp'].dt.dayofyear

print(f"   ✅ Test data created: {len(df_test)} samples")
print(f"   Date: {df_test['timestamp'].min()} to {df_test['timestamp'].max()}")
print(f"   Prices: {df_test['price'].min():.2f} - {df_test['price'].max():.2f} EUR/MWh")
print(f"   Columns: {list(df_test.columns)}\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Load forecaster
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 2/4] Loading 4-year forecaster...")

try:
    from common.price_forecaster_integration1 import load_price_forecaster
    
    forecaster = load_price_forecaster()
    
    if not forecaster.is_ready:
        print("   ❌ Forecaster not ready!")
        exit(1)
    
    print(f"   ✅ Forecaster loaded")
    print(f"   Model: {forecaster.model is not None}")
    print(f"   Scaler: {forecaster.scaler is not None}")
    print(f"   Features: {len(forecaster.feature_cols)} features loaded\n")

except Exception as e:
    print(f"   ❌ Error loading forecaster: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Test prediction
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 3/4] Running 24-hour forecast...")

try:
    forecast = forecaster.get_forecast_da_24h(df_test)
    
    print(f"   ✅ Forecast generated")
    print(f"   Shape: {forecast.shape}")
    print(f"   Range: {forecast.min():.2f} - {forecast.max():.2f} EUR/MWh")
    print(f"   Mean: {forecast.mean():.2f} EUR/MWh")
    print(f"   Std: {forecast.std():.2f} EUR/MWh\n")

except Exception as e:
    print(f"   ❌ Error: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Display results
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 4/4] Results - 24 Hour Forecast\n")

print("╔════════╦═══════════╦═══════════╦═══════════╦═══════════╗")
print("║ Hour   ║ DA Real   ║ Forecast  ║ Error     ║ Error %   ║")
print("╠════════╬═══════════╬═══════════╬═══════════╬═══════════╣")

errors = []
for hour in range(24):
    idx_start = hour * 4
    idx_end = (hour + 1) * 4
    
    real_avg = df_test['price'].iloc[idx_start:idx_end].mean()
    forecast_avg = forecast[idx_start:idx_end].mean()
    error = abs(real_avg - forecast_avg)
    error_pct = (error / real_avg * 100) if real_avg > 0 else 0
    
    errors.append(error)
    
    print(f"║ {hour:02d}:00 ║ {real_avg:9.2f} ║ {forecast_avg:9.2f} ║ {error:9.2f} ║ {error_pct:8.2f}% ║")

print("╚════════╩═══════════╩═══════════╩═══════════╩═══════════╝\n")

# Statistics
mae = np.mean(errors)
rmse = np.sqrt(np.mean(np.array(errors)**2))
max_error = np.max(errors)
min_error = np.min(errors)

print("📊 STATISTICS:")
print(f"   Mean Absolute Error (MAE):  {mae:.3f} EUR/MWh")
print(f"   Root Mean Square Error:     {rmse:.3f} EUR/MWh")
print(f"   Max Error:                  {max_error:.3f} EUR/MWh")
print(f"   Min Error:                  {min_error:.3f} EUR/MWh")
print(f"   Mean Error %:               {np.mean([e/df_test['price'].iloc[h*4].mean() for h, e in enumerate(errors)])*100:.2f}%\n")

# ─────────────────────────────────────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

print("[EXTRA] Creating visualization...\n")

fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Plot 1: Forecast vs Real
axes[0].plot(df_test['price'].values, label='DA Real', color='orange', linewidth=2, marker='o', markersize=3)
axes[0].plot(forecast, label='Forecast (4-year model)', color='purple', linewidth=2, linestyle='--', marker='x', markersize=3)
axes[0].set_xlabel('15-min Timestep')
axes[0].set_ylabel('Price (EUR/MWh)')
axes[0].set_title('24-Hour Price Forecast vs Real Data')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Hourly Error
hours_plot = list(range(24))
errors_hourly = []
for hour in range(24):
    idx_start = hour * 4
    idx_end = (hour + 1) * 4
    real_avg = df_test['price'].iloc[idx_start:idx_end].mean()
    forecast_avg = forecast[idx_start:idx_end].mean()
    error = abs(real_avg - forecast_avg)
    errors_hourly.append(error)

axes[1].bar(hours_plot, errors_hourly, color='red', alpha=0.7)
axes[1].axhline(y=mae, color='green', linestyle='--', linewidth=2, label=f'Mean Error: {mae:.3f}')
axes[1].set_xlabel('Hour of Day')
axes[1].set_ylabel('Absolute Error (EUR/MWh)')
axes[1].set_title('Hourly Prediction Error')
axes[1].set_xticks(range(24))
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('test_model_4years_results.png', dpi=150)
print("   ✅ Plot saved: test_model_4years_results.png\n")

# ─────────────────────────────────────────────────────────────────────────────
# FINAL VERDICT
# ─────────────────────────────────────────────────────────────────────────────

print("="*80)
print("✅ TEST COMPLETE!")
print("="*80)

if mae < 1.0:
    print(f"\n🎉 EXCELLENT! MAE = {mae:.3f} EUR/MWh (Very accurate!)")
    print("   The 4-year model is performing PERFECTLY!")
elif mae < 2.0:
    print(f"\n✅ GOOD! MAE = {mae:.3f} EUR/MWh (Good accuracy)")
    print("   The model works well!")
else:
    print(f"\n⚠️  WARNING! MAE = {mae:.3f} EUR/MWh (High error)")
    print("   Check the temporal features in df_test!")

print(f"\n📊 Expected MAE from training: 0.188 EUR/MWh")
print(f"📊 Actual MAE on test data:    {mae:.3f} EUR/MWh")

print("\n" + "="*80 + "\n")