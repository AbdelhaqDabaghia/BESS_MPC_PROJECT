"""
price_forecaster_lstm_v2.py
Inférence pour le modèle LSTM V2 (Prix + Exogènes + Physique)
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import os

# Definition du modèle (Doit correspondre exactement à l'entraînement)
class LSTMForecaster(nn.Module):
    """LSTM model for day-ahead price forecasting with attention."""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, 
                 output_size: int, dropout: float = 0.2):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Attention layer
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softmax(dim=1)
        )
        
        # Fully connected decoder
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size)
        )
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = self.attention(lstm_out)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        output = self.fc(context)
        return output

# Chemin par défaut
MODEL_PATH = Path(__file__).parent / "lstm_model_v2.pth"

class LSTMPriceForecasterV2:
    """Wrapper pour le modèle LSTM V2."""
    
    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path if model_path else MODEL_PATH
        self.model = None
        self.feature_scaler = None
        self.price_scaler = None
        self.config = None
        self.sequence_length = 96 # 24h
        
        if os.path.exists(self.model_path):
            self._load_model()
        else:
            print(f"[ERROR] Modèle non trouvé à {self.model_path}")

    def _load_model(self):
        print(f"[LSTM-V2] Chargement du modèle depuis {self.model_path}...")
        try:
            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
            
            # Charger config et scalers
            self.config = checkpoint['config']
            self.feature_scaler = checkpoint['feature_scaler']
            self.price_scaler = checkpoint['price_scaler']
            
            # Initialiser le modèle
            self.model = LSTMForecaster(
                input_size=self.config['input_size'],
                hidden_size=self.config['hidden_size'],
                num_layers=self.config['num_layers'],
                output_size=self.config['output_size'],
                dropout=self.config['dropout']
            ).to(self.device)
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            print("[LSTM-V2] Modèle chargé avec succès.")
            
        except Exception as e:
            print(f"[LSTM-V2] Erreur de chargement: {e}")
            import traceback
            traceback.print_exc()

    def _prepare_features(self, df_input):
        """Prépare les features pour l'inférence (doit matcher prepare_data de l'entraînement)."""
        df = df_input.copy()
        
        # S'assurer que datetime est bien parsé
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'])
        elif 'timestamp' in df.columns:
            df['datetime'] = pd.to_datetime(df['timestamp'])
            
        # Feature Engineering identique à l'entraînement
        # 1. Temporal features
        df['hour'] = df['datetime'].dt.hour
        df['minute'] = df['datetime'].dt.minute
        df['day_of_week'] = df['datetime'].dt.dayofweek
        
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
        df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)
        
        # 2. Physics features calculation if missing
        if 'velocity' not in df.columns:
            df['velocity'] = df['price'].diff().fillna(0)
        
        if 'acceleration' not in df.columns:
            # Besoin de velocity pour calculer acceleration
            if 'velocity' not in df.columns: 
                 df['velocity'] = df['price'].diff().fillna(0)
            df['acceleration'] = df['velocity'].diff().fillna(0)
            
        df['abs_acceleration'] = df['acceleration'].abs()
        
        # 3. Forecast features (Load, Wind, Solar)
        # Si ces colonnes manquent, on doit soit les récupérer, soit mettre 0 (fallback)
        # Pour l'APP2, on s'attend à ce que le CSV lu ait ces colonnes.
        forecast_cols = ['load_forecast', 'wind_onshore_forecast', 'wind_offshore_forecast', 'solar_forecast']
        for col in forecast_cols:
            if col not in df.columns:
                # print(f"[WARN] Colonne manquante {col}, remplacée par 0")
                df[col] = 0.0
                
        # Sélection finale des colonnes (Ordre IMPORTANT)
        feature_cols = [
            'price',
            'velocity', 
            'abs_acceleration',
            'load_forecast',
            'wind_onshore_forecast',
            'wind_offshore_forecast', 
            'solar_forecast',
            'hour_sin', 'hour_cos',
            'minute_sin', 'minute_cos',
            'dow_sin', 'dow_cos'
        ]
        
        # Extraction et gestion NaN/Inf
        features = df[feature_cols].values
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        return features

    def predict(self, df_history):
        """
        Génère une prédiction à partir de l'historique.
        Args:
            df_history: DataFrame contenant au moins 96 lignes d'historique
        Returns:
            dict: {'prices': np.array(96), 'actions': np.array(96)}
        """
        if self.model is None:
            return None
            
        # Prendre les dernières 96 lignes
        if len(df_history) < self.sequence_length:
            print(f"[WARN] Historique insuffisant ({len(df_history)} < {self.sequence_length})")
            return None
            
        df_seq = df_history.tail(self.sequence_length).copy()
        
        # Préparer features
        features_raw = self._prepare_features(df_seq)
        
        # Normaliser
        if self.feature_scaler is None:
             print("[ERROR] Feature scaler non chargé")
             return None
             
        features_scaled = self.feature_scaler.transform(features_raw)
        
        # Tensor
        x_tensor = torch.FloatTensor(features_scaled).unsqueeze(0).to(self.device)
        
        # Inférence
        with torch.no_grad():
            output_scaled = self.model(x_tensor)
            
        # Inverse transform
        if self.price_scaler is None:
             print("[ERROR] Price scaler non chargé")
             return None
             
        forecast_prices = self.price_scaler.inverse_transform(output_scaled.cpu().numpy()).flatten()
        
        # Le modèle V2 ne prédit pas directement les actions ("Idle", "Charge", "Discharge")
        # contrairement à l'ancien Multi-Task. On va dériver des actions simples basées sur le prix.
        # Stratégie simple : Charge quand prix bas (Q1), Décharge quand prix haut (Q4)
        # Note: Ceci est une heuristique pour compatibilité d'interface
        p_low = np.percentile(forecast_prices, 25)
        p_high = np.percentile(forecast_prices, 75)
        
        actions = np.zeros_like(forecast_prices, dtype=int)
        actions[forecast_prices <= p_low] = 1 # Charge
        actions[forecast_prices >= p_high] = 2 # Discharge
        
        return {
            'prices': forecast_prices,
            'actions': actions
        }

    def get_forecast_da_24h(self, df_history):
        """Retourne juste le tableau des prix prédits (96 step)."""
        res = self.predict(df_history)
        return res['prices'] if res is not None else None

    def get_forecast_with_uncertainty(self, df_history, n_samples=20):
        """MC Dropout pour l'incertitude."""
        if self.model is None: return None
        
        # Activer dropout en mode eval
        self.model.train() 
        
        df_seq = df_history.tail(self.sequence_length).copy()
        features_raw = self._prepare_features(df_seq)
        features_scaled = self.feature_scaler.transform(features_raw)
        x_tensor = torch.FloatTensor(features_scaled).unsqueeze(0).to(self.device)
        
        predictions = []
        with torch.no_grad():
             for _ in range(n_samples):
                 # Attention: pour activer dropout, il faut que le modèle soit en mode train()
                 # OU utiliser une implémentation custom de dropout.
                 # Ici self.model.train() active le dropout
                 out = self.model(x_tensor)
                 pred = self.price_scaler.inverse_transform(out.cpu().numpy()).flatten()
                 predictions.append(pred)
        
        self.model.eval() # Remettre en eval
        
        predictions = np.array(predictions)
        mu = np.mean(predictions, axis=0)
        sigma = np.std(predictions, axis=0)
        
        # Student-t params approx (nu > 2 ensures variance existence)
        nu = np.full_like(mu, 5.0) 
        
        return {
            'mu': mu,
            'sigma': sigma,
            'nu': nu,
            'lower_95': mu - 1.96 * sigma,
            'upper_95': mu + 1.96 * sigma
        }

def load_price_forecaster():
    return LSTMPriceForecasterV2()
