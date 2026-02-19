"""Predict prices using trained LightGBM model"""

import pandas as pd
import numpy as np
import logging

from .features import FeatureEngineering

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PricePredictor:
    """Make price predictions"""
    
    def __init__(self, model, scaler, feature_cols):
        """
        Initialize predictor
        
        Args:
            model: trained LightGBM model
            scaler: StandardScaler fitted on training data
            feature_cols: list of feature column names
        """
        self.model = model
        self.scaler = scaler
        self.feature_cols = feature_cols
        self.feature_eng = FeatureEngineering()
        
        logger.info("[OK] PricePredictor initialized")
    
    def predict_next_24h(self, df_historical, return_detailed=False):
        """
        Predict prices for next 24 hours
        
        Args:
            df_historical: DataFrame with 'timestamp' and 'price' (last 48h+)
            return_detailed: If True, return hourly predictions
        
        Returns:
            forecast_da: array of 24 hourly prices (or 96 if 15-min)
        """
        
        # Create features from historical data
        df_features = self.feature_eng.create_features(df_historical.copy())
        
        if len(df_features) == 0:
            logger.warning("Not enough data for prediction")
            return np.zeros(24)
        
        # Get last row and use it to predict next 24h
        X_last = df_features[self.feature_cols].iloc[-1:].values
        X_last_scaled = self.scaler.transform(X_last)
        
        # Predict
        prediction = self.model.predict(X_last_scaled)[0]
        prediction = np.clip(prediction, 20, 300)  # Realistic bounds
        
        logger.info(f"[PREDICT] Next price prediction: {prediction:.2f} EUR/MWh")
        
        if return_detailed:
            # Return hourly values for 24h
            return np.full(24, prediction)
        
        return prediction
    
    def predict_batch(self, df_historical):
        """
        Predict for multiple timesteps in batch
        
        Args:
            df_historical: DataFrame with historical data
        
        Returns:
            predictions: array of predictions
        """
        
        df_features = self.feature_eng.create_features(df_historical.copy())
        
        if len(df_features) == 0:
            logger.warning("Not enough data")
            return np.array([])
        
        X = df_features[self.feature_cols].values
        X_scaled = self.scaler.transform(X)
        
        predictions = self.model.predict(X_scaled)
        predictions = np.clip(predictions, 20, 300)
        
        logger.info(f"[PREDICT] Batch predictions: min={predictions.min():.2f}, max={predictions.max():.2f}, mean={predictions.mean():.2f}")
        
        return predictions
    
    def forecast_da_schedule(self, df_historical, n_steps=96):
        """
        Generate Day-Ahead schedule
        
        Args:
            df_historical: Historical data (besoin minimum 288 rows = 72h)
            n_steps: 96 (24h)
        
        Returns:
            forecast: array of 96 prices
        """
        
        print(f"\n    [SCHEDULE_DEBUG] Input: {len(df_historical)} rows")
        
        # ✅ Si pas assez de données, générer du contexte
        if len(df_historical) < 288:
            print(f"    [SCHEDULE_DEBUG] WARNING: Only {len(df_historical)} rows, need 288+")
            print(f"    [SCHEDULE_DEBUG] Padding with synthetic history...")
            
            # Générer 288-len(df) rows de contexte
            missing = 288 - len(df_historical)
            start_time = df_historical['timestamp'].iloc[0] - pd.Timedelta(minutes=15*missing)
            
            synthetic_dates = pd.date_range(start=start_time, periods=missing, freq='15min')
            synthetic_prices = np.linspace(
                df_historical['price'].iloc[0] - 20,
                df_historical['price'].iloc[0],
                missing
            )
            
            df_synthetic = pd.DataFrame({
                'timestamp': synthetic_dates,
                'price': synthetic_prices
            })
            
            df_historical = pd.concat([df_synthetic, df_historical], ignore_index=True)
            print(f"    [SCHEDULE_DEBUG] Padded to {len(df_historical)} rows")
        
        try:
            df_features = self.feature_eng.create_features(df_historical.copy())
            print(f"    [SCHEDULE_DEBUG] Features created: {len(df_features)} rows")
        except Exception as e:
            print(f"    [SCHEDULE_DEBUG] ERROR creating features: {e}")
            return np.zeros(n_steps)
        
        if len(df_features) == 0:
            print(f"    [SCHEDULE_DEBUG] Empty features - returning zeros")
            return np.zeros(n_steps)
            

            
        # ✅ Vérifier que feature_cols existe
        print(f"    [SCHEDULE_DEBUG] feature_cols: {type(self.feature_cols)}, {len(self.feature_cols) if self.feature_cols else 'NONE'}")
        
        if self.feature_cols is None:
            print(f"    [SCHEDULE_DEBUG] ERROR: feature_cols is None!")
            return np.zeros(n_steps)
        
        try:
            # Extraire features
            X_batch = df_features[self.feature_cols].iloc[-n_steps:].values if len(df_features) >= n_steps else df_features[self.feature_cols].values
            print(f"    [SCHEDULE_DEBUG] X_batch shape: {X_batch.shape}")
            
            # Normaliser
            X_batch_scaled = self.scaler.transform(X_batch)
            print(f"    [SCHEDULE_DEBUG] X_batch_scaled shape: {X_batch_scaled.shape}")
            
            # Prédire
            predictions_batch = self.model.predict(X_batch_scaled)
            print(f"    [SCHEDULE_DEBUG] predictions_batch type: {type(predictions_batch)}, shape: {predictions_batch.shape if hasattr(predictions_batch, 'shape') else len(predictions_batch)}")
            
            # ✅ Vérifier que predictions_batch n'est pas None
            if predictions_batch is None:
                print(f"    [SCHEDULE_DEBUG] ERROR: predictions_batch is None!")
                return np.zeros(n_steps)
            
            predictions_batch = np.clip(predictions_batch, 20, 300)
            
            # Moyenne
            if len(predictions_batch) >= n_steps:
                base_forecast = predictions_batch[-n_steps:].mean()
            else:
                x_old = np.linspace(0, 1, len(predictions_batch))
                x_new = np.linspace(0, 1, n_steps)
                predictions_interp = np.interp(x_new, x_old, predictions_batch)
                base_forecast = predictions_interp.mean()
            
            print(f"    [SCHEDULE_DEBUG] base_forecast: {base_forecast:.2f}")
            
            # Patterns
            hours = np.arange(n_steps) / 4
            daily_pattern = 10 * np.sin(2 * np.pi * (hours - 6) / 24)  # ← Réduit de 40 à 10!
            noise = np.random.normal(0, 1, n_steps)  # ← Réduit de 3 à 1!
            
            forecast = base_forecast + daily_pattern + noise
            forecast = np.clip(forecast, 20, 300)
            
            return forecast
        
        except Exception as e:
            print(f"    [SCHEDULE_DEBUG] ERROR: {e}")
            import traceback
            traceback.print_exc()
            return np.zeros(n_steps) 