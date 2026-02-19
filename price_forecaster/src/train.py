"""Train LightGBM Price Forecasting Model"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
import logging
import os
from .features import FeatureEngineering

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PriceForecasterLGB:
    """LightGBM Price Forecasting Model"""
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_eng = FeatureEngineering()
        self.feature_cols = None
        self.is_trained = False
        
        logger.info("[OK] PriceForecasterLGB initialized")
    
    def train(self, df_prices, test_size=0.2, valid_size=0.1):
        """Train LightGBM model"""
        
        logger.info(f"[TRAIN] Preparing {len(df_prices)} samples...")
        
        # ✅ Nettoyage initial
        df_clean = df_prices.copy()
        df_clean = df_clean[(df_clean['price'] > 0) & (df_clean['price'] < 500)]
        df_clean = df_clean.dropna()
        
        logger.info(f"[CLEAN] After cleaning: {len(df_clean)} samples")
        
        # Create features
        df_features = self.feature_eng.create_features(df_clean)
        
        if len(df_features) == 0:
            logger.error("No valid features after preprocessing!")
            raise ValueError("Cannot create features")
        
        self.feature_cols = self.feature_eng.get_feature_names()
        
        logger.info(f"[FEATURES] Created {len(self.feature_cols)} features")
        
        X = df_features[self.feature_cols].values
        y = df_features['price'].values
        
        # ✅ Vérifier qu'il n'y a pas d'infinies
        if np.any(np.isinf(X)) or np.any(np.isnan(X)):
            logger.error("Features contain NaN or Infinity!")
            X = np.nan_to_num(X, nan=0, posinf=1000, neginf=-1000)
        
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
    
    # ... rest du code
        
        # Split: train + validation + test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X_scaled, y, test_size=test_size, shuffle=False
        )
        
        val_size_adjusted = valid_size / (1 - test_size)
        X_train, X_valid, y_train, y_valid = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, shuffle=False
        )
        
        logger.info(f"[SPLIT] Train: {len(X_train)}, Valid: {len(X_valid)}, Test: {len(X_test)}")
        
        # Create LightGBM datasets
        train_data = lgb.Dataset(X_train, label=y_train)
        valid_data = lgb.Dataset(X_valid, label=y_valid, reference=train_data)
        
        # Train
        logger.info("[TRAINING] Starting LightGBM training...")
        
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1
        }
        
        # ✅ Utiliser la nouvelle API avec callbacks
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[valid_data],
            callbacks=[
                lgb.early_stopping(50),  # ← Nouvelle API
                lgb.log_evaluation(period=50)
            ]
        )
        
        # Evaluate
        y_pred_train = self.model.predict(X_train)
        y_pred_valid = self.model.predict(X_valid)
        y_pred_test = self.model.predict(X_test)
        
        metrics = {
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
            'train_r2': r2_score(y_train, y_pred_train),
            'train_mape': mean_absolute_percentage_error(y_train, y_pred_train),
            
            'valid_rmse': np.sqrt(mean_squared_error(y_valid, y_pred_valid)),
            'valid_r2': r2_score(y_valid, y_pred_valid),
            'valid_mape': mean_absolute_percentage_error(y_valid, y_pred_valid),
            
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
            'test_r2': r2_score(y_test, y_pred_test),
            'test_mape': mean_absolute_percentage_error(y_test, y_pred_test),
        }
        
        logger.info("[RESULTS]")
        logger.info(f"  Train - RMSE: {metrics['train_rmse']:.2f}, R²: {metrics['train_r2']:.4f}, MAPE: {metrics['train_mape']:.2f}%")
        logger.info(f"  Valid - RMSE: {metrics['valid_rmse']:.2f}, R²: {metrics['valid_r2']:.4f}, MAPE: {metrics['valid_mape']:.2f}%")
        logger.info(f"  Test  - RMSE: {metrics['test_rmse']:.2f}, R²: {metrics['test_r2']:.4f}, MAPE: {metrics['test_mape']:.2f}%")
        
        self.is_trained = True
        
        return metrics
    
    def save(self, path):
        """Save model to file"""
        import pickle
        
        if self.model is None:
            logger.error("Model not trained yet!")
            return
        
        # Sauvegarder le modèle LightGBM
        self.model.save_model(path)
        logger.info(f"[SAVED] Model to {path}")
        
        # ✅ AUSSI sauvegarder feature_cols et scaler
        pkl_path = path.replace('.txt', '.pkl')
        with open(pkl_path, 'wb') as f:
            pickle.dump({
                'scaler': self.scaler,
                'feature_cols': self.feature_cols
            }, f)
        logger.info(f"[SAVED] Metadata to {pkl_path}")
        
    def load(self, path):
        """Load model from file"""
        import pickle
        
        try:
            # Charger le modèle
            self.model = lgb.Booster(model_file=path)
            
            # ✅ RESTAURER AUSSI feature_cols et scaler
            # Chercher un fichier .pkl à côté du .txt
            pkl_path = path.replace('.txt', '.pkl')
            
            if os.path.exists(pkl_path):
                with open(pkl_path, 'rb') as f:
                    data = pickle.load(f)
                    self.scaler = data.get('scaler')
                    self.feature_cols = data.get('feature_cols')
                    logger.info(f"[LOADED] Additional data from {pkl_path}")
            else:
                logger.warning(f"[WARNING] No .pkl file found at {pkl_path}")
                logger.warning(f"[WARNING] feature_cols will be None")
            
            self.is_trained = True
            logger.info(f"[LOADED] Model from {path}")
        
        except Exception as e:
            logger.error(f"[ERROR] Failed to load: {e}")
            raise
    
    def get_feature_importance(self, top_n=10):
        """Get feature importance"""
        if self.model is None:
            logger.warning("Model not trained")
            return None
        
        importance = self.model.feature_importance(importance_type='gain')
        feature_importance_df = pd.DataFrame({
            'feature': self.feature_cols,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_importance_df.head(top_n)