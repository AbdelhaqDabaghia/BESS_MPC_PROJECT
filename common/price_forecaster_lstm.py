"""
price_forecaster_lstm.py
Intégration dynamique des modèles LSTM (Physique Avancée ou Pure Physique)
"""

import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import os

# Chemins vers les modèles
MODEL_MT_PATH = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\models\best_multitask_lstm.pt"
MODEL_PURE_PATH = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\models\pure_physics_lstm.pt"

class LSTMPriceForecaster:
    """Wrapper dynamique pour les modèles LSTMMultiTask."""
    
    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scaler = None
        self.y_price_scaler = None
        self.config = None
        
        # Choisir le modèle (par défaut Pure Physics si disponible, sinon Multi-Task)
        if model_path is None:
            model_path = MODEL_PURE_PATH if os.path.exists(MODEL_PURE_PATH) else MODEL_MT_PATH
            
        if os.path.exists(model_path):
            self._load_model(model_path)
        else:
            print(f"[ERROR] Aucun modèle trouvé à {model_path}")
    
    def _load_model(self, model_path):
        """Charge le modèle et détecte son architecture via la config sauvegardée."""
        # On importe dynamiquement pour éviter les conflits
        is_pure = "pure_physics" in model_path
        
        if is_pure:
            from common.LSTM_pure_physics import LSTMPurePhysics as ModelClass
        else:
            from common.LSTM import LSTMMultiTask as ModelClass
            
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.config = checkpoint['config']
        self.scaler = checkpoint['scaler']
        self.y_price_scaler = checkpoint['y_price_scaler']
        
        # Recréer le modèle
        if is_pure:
             self.model = ModelClass(
                input_size=self.config['input_size'],
                hidden_size=self.config['hidden_size'],
                forecast_horizon=self.config['forecast_horizon']
            ).to(self.device)
        else:
            self.model = ModelClass(
                input_size=self.config['input_size'],
                hidden_size=self.config['hidden_size'],
                num_layers=self.config.get('num_layers', 1),
                forecast_horizon=self.config['forecast_horizon'],
                dropout=self.config.get('dropout', 0)
            ).to(self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        self.is_pure = is_pure
        self.seq_len = 480 if is_pure else 96
        
        print(f"[LSTM-WRAP] Modèle chargé: {os.path.basename(model_path)}")
        print(f"            Type: {'Pure Physics' if is_pure else 'Advanced'}")
        print(f"            Context: {self.seq_len} steps | Inputs: {self.config['input_size']}")

    def _create_features(self, df):
        """Extrait les features selon le type de modèle chargé."""
        features_list = []
        
        # 1. Price
        features_list.append(df['price'].values.reshape(-1, 1))
        
        if self.is_pure:
            # Modèle Pure Physique : Prix + Accélération uniquement
            if 'acceleration' not in df.columns:
                 v = df['price'].diff().fillna(0)
                 df['acceleration'] = v.diff().fillna(0)
            features_list.append(df['acceleration'].fillna(0).values.reshape(-1, 1))
        else:
            # Modèle Complet : DateTime + Physics + Forecasts
            dt_col = 'datetime' if 'datetime' in df.columns else 'timestamp'
            dt = pd.to_datetime(df[dt_col])
            hour = dt.dt.hour.values
            features_list.append(np.sin(2 * np.pi * hour / 24).reshape(-1, 1))
            features_list.append(np.cos(2 * np.pi * hour / 24).reshape(-1, 1))
            dow = dt.dt.dayofweek.values
            features_list.append(np.sin(2 * np.pi * dow / 7).reshape(-1, 1))
            features_list.append(np.cos(2 * np.pi * dow / 7).reshape(-1, 1))
            
            if 'velocity' not in df.columns:
                v = df['price'].diff().fillna(0)
                df['velocity'] = v
                df['acceleration'] = v.diff().fillna(0)
                df['jerk'] = df['acceleration'].diff().fillna(0)
                df['snap'] = df['jerk'].diff().fillna(0)

            for col in ['velocity', 'acceleration', 'jerk', 'snap']:
                 features_list.append(df[col].fillna(0).values.reshape(-1, 1))
            
            for col in ['load_forecast', 'wind_onshore_forecast', 'solar_forecast']:
                val = df[col].fillna(0).values.reshape(-1,1) if col in df.columns else np.zeros((len(df),1))
                features_list.append(val)
            
            # Net Load Proxy
            if all(c in df.columns for c in ['load_forecast', 'wind_onshore_forecast', 'solar_forecast']):
                 net_load = df['load_forecast'] - df['wind_onshore_forecast'] - df['solar_forecast']
                 features_list.append(net_load.fillna(0).values.reshape(-1, 1))
            else:
                 features_list.append(np.zeros((len(df), 1)))

        return np.concatenate(features_list, axis=1)

    def predict(self, df_history):
        """Prédit prix et actions avec le contexte approprié (96 ou 480)."""
        if self.model is None: return None
            
        # Context window selon le modèle
        df = df_history.tail(self.seq_len).copy()
        if len(df) < self.seq_len:
            # Padding si historique insuffisant
            pad_size = self.seq_len - len(df)
            first_row = df.iloc[[0]].copy()
            # On met à 0 uniquement les colonnes numériques
            numeric_cols = first_row.select_dtypes(include=[np.number]).columns
            first_row[numeric_cols] = 0
            df = pd.concat([first_row] * pad_size + [df])
        
        X_raw = self._create_features(df)
        X_scaled = self.scaler.transform(X_raw)
        x_tensor = torch.FloatTensor(X_scaled).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            mu, _, _, action_logits = self.model(x_tensor)
            
        mu_real = self.y_price_scaler.inverse_transform(mu.cpu().numpy().flatten().reshape(-1, 1)).flatten()
        action_indices = torch.argmax(torch.softmax(action_logits, dim=-1), dim=-1).cpu().numpy().flatten()
        
        return {'prices': mu_real, 'actions': action_indices}

    def get_forecast_da_24h(self, df_history):
        res = self.predict(df_history)
        return res['prices'] if res else None

def load_price_forecaster():
    return LSTMPriceForecaster()
