import sys
import os
import pandas as pd
import numpy as np
import logging

# ✅ AJOUTER CES LIGNES AU DÉBUT
script_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(script_dir, 'data', 'prices.csv')
model_path = os.path.join(script_dir, 'models', 'lgb_price_model.txt')

# Add src to path
sys.path.insert(0, os.path.join(script_dir, 'src'))

from src.train import PriceForecasterLGB
from src.predict import PricePredictor

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main execution"""
    
    print("\n" + "="*80)
    print("PRICE FORECASTING WITH LIGHTGBM (15-min resolution)")
    print("="*80)
    
    # ─────────────────────────────────────────────────────────
    # STEP 1: Load data
    # ─────────────────────────────────────────────────────────
    
    print("\n[STEP 1] Loading data...")
    print(f"  Path: {data_path}")
    
    # ✅ Vérifier que le fichier existe
    if not os.path.exists(data_path):
        print(f"  ❌ ERROR: File not found: {data_path}")
        return
    
    df = pd.read_csv(data_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    logger.info(f"Loaded {len(df)} price samples (15-min resolution)")
    logger.info(f"= {len(df)/96:.1f} days of data")
    logger.info(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    logger.info(f"Price range: {df['price'].min():.2f} - {df['price'].max():.2f} EUR/MWh")
    
    # ─────────────────────────────────────────────────────────
    # STEP 2: Train model
    # ─────────────────────────────────────────────────────────
    
    print("\n[STEP 2] Training model...")
    
    forecaster = PriceForecasterLGB()
    metrics = forecaster.train(df, test_size=0.2)
    
    # ─────────────────────────────────────────────────────────
    # STEP 3: Save model
    # ─────────────────────────────────────────────────────────
    
    print("\n[STEP 3] Saving model...")
    
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    forecaster.save(model_path)
    
    # ─────────────────────────────────────────────────────────
    # STEP 4: Feature importance
    # ─────────────────────────────────────────────────────────
    
    print("\n[STEP 4] Feature importance:")
    
    importance = forecaster.get_feature_importance(top_n=15)
    if importance is not None:
        for idx, row in importance.iterrows():
            print(f"  {row['feature']:30s}: {row['importance']:10.0f}")
    
    # ─────────────────────────────────────────────────────────
    # STEP 5: Make predictions
    # ─────────────────────────────────────────────────────────
    
    print("\n[STEP 5] Making predictions...")
    
    predictor = PricePredictor(
        forecaster.model,
        forecaster.scaler,
        forecaster.feature_cols
    )
    
    # Predict next 24h (96 × 15min steps)
    df_hist = df.tail(288).copy()  # Last 72 hours
    forecast_24h = predictor.forecast_da_schedule(df_hist, n_steps=96)
    
    print(f"\n✅ Day-Ahead Forecast (24 hours, 15-min resolution):")
    print(f"   Min: {forecast_24h.min():.2f} EUR/MWh")
    print(f"   Max: {forecast_24h.max():.2f} EUR/MWh")
    print(f"   Mean: {forecast_24h.mean():.2f} EUR/MWh")
    
    print(f"\n   Hourly average prices:")
    for h in range(24):
        prices_hour = forecast_24h[h*4:(h+1)*4]
        print(f"   {h:02d}:00 - {h:02d}:45 → {prices_hour.mean():.2f} EUR/MWh " +
              f"(range: {prices_hour.min():.2f}-{prices_hour.max():.2f})")
    
    print(f"\n   15-min prices for first 2 hours:")
    for i in range(8):
        time = f"{i//4:02d}:{(i%4)*15:02d}"
        print(f"   {time} → {forecast_24h[i]:.2f} EUR/MWh")
    
    # ─────────────────────────────────────────────────────────
    # STEP 6: Summary
    # ─────────────────────────────────────────────────────────
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"\n✅ Model Performance:")
    print(f"   Train R²: {metrics['train_r2']:.4f}")
    print(f"   Valid R²: {metrics['valid_r2']:.4f}")
    print(f"   Test R²:  {metrics['test_r2']:.4f}")
    print(f"\n✅ Resolution: 15 minutes")
    print(f"✅ Forecast: 96 points (24 hours)")
    print(f"✅ Model saved: {model_path}")
    print(f"✅ Ready for BESS optimizer integration!\n")


if __name__ == '__main__':
    main()