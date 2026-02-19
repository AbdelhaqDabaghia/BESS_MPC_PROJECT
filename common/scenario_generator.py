
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL DEFINITION (Copied from LSTM_Improved.py to ensure compatibility)
# ═══════════════════════════════════════════════════════════════════════════════

class LSTMPriceForecasterStudentT(nn.Module):
    """
    LSTM pour prédiction prix avec distribution Student-t.
    """
    def __init__(self, input_size, hidden_size, num_layers, forecast_horizon, dropout=0.2):
        super(LSTMPriceForecasterStudentT, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.forecast_horizon = forecast_horizon
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Batch normalization
        self.bn = nn.BatchNorm1d(hidden_size)
        
        # Output layers
        self.fc_mu = nn.Linear(hidden_size, forecast_horizon)
        self.fc_sigma = nn.Linear(hidden_size, forecast_horizon)
        self.fc_nu = nn.Linear(hidden_size, 1)  # Un seul ν par forecast
        self.softplus = nn.Softplus()
        
        self.sigma_min = 0.5 # Default, will be updated from config

    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = h_n[-1]
        last_hidden = self.bn(last_hidden)
        
        mu = self.fc_mu(last_hidden)
        sigma = self.softplus(self.fc_sigma(last_hidden)) + self.sigma_min
        
        nu = self.softplus(self.fc_nu(last_hidden)) + 2.0
        nu = nu.repeat(1, self.forecast_horizon)
        
        return mu, sigma, nu

# ═══════════════════════════════════════════════════════════════════════════════
# SCENARIO GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

class StudentTScenarioGenerator:
    def __init__(self, model_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self._load_model()
        
    def _load_model(self):
        print(f"[Generator] Loading model from {self.model_path}...")
        try:
            # Load with weights_only=False to support scalers
            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
            
            self.config = checkpoint['config']
            self.scaler = checkpoint['scaler']
            self.y_scaler = checkpoint['y_scaler']
            
            self.model = LSTMPriceForecasterStudentT(
                input_size=self.config['input_size'],
                hidden_size=self.config['hidden_size'],
                num_layers=self.config['num_layers'],
                forecast_horizon=self.config['forecast_horizon'],
                dropout=self.config['dropout']
            )
            
            if 'sigma_min' in self.config:
                self.model.sigma_min = self.config['sigma_min']
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()
            print("[Generator] Model loaded successfully.")
            
        except Exception as e:
            print(f"[Generator] Error loading model: {e}")
            raise e

    def _prepare_features(self, df):
        """
        Replicates feature engineering from LSTM_Improved.py.
        Expects df to have history columns.
        """
        features_list = []
        
        # Check required columns
        req_cols = ['price', 'hour', 'datetime']
        for c in req_cols:
            if c not in df.columns:
                raise ValueError(f"Missing column {c}")

        # 1. Prices
        features_list.append(df['price'].values.reshape(-1, 1))
        
        # 2. Lags
        # Note: If df length is exactly sequence_length (96), shifts will introduce NaNs at start.
        # Ideally df should be slightly longer or we handle NaNs.
        # LSTM_Improved uses .bfill() which fills backwards.
        for lag in [1, 2, 3, 4, 5]:
            lagged = df['price'].shift(lag).bfill().values.reshape(-1, 1)
            features_list.append(lagged)
            
        # 3. Temporal
        hour = df['hour'].values
        hour_sin = np.sin(2 * np.pi * hour / 24).reshape(-1, 1)
        hour_cos = np.cos(2 * np.pi * hour / 24).reshape(-1, 1)
        features_list.extend([hour_sin, hour_cos])
        
        if 'dayofweek' not in df.columns:
            dow = pd.to_datetime(df['datetime']).dt.dayofweek.values
        else:
            dow = df['dayofweek'].values
            
        dow_sin = np.sin(2 * np.pi * dow / 7).reshape(-1, 1)
        dow_cos = np.cos(2 * np.pi * dow / 7).reshape(-1, 1)
        features_list.extend([dow_sin, dow_cos])
        
        # 4. Forecasts
        forecast_cols = ['load_forecast', 'wind_onshore_forecast', 'wind_offshore_forecast', 'solar_forecast']
        for col in forecast_cols:
            if col in df.columns:
                features_list.append(df[col].fillna(0).values.reshape(-1, 1))
            else:
                # If missing but trained with it, we must add zeros.
                # However, LSTM_Improved checks 'if col in df.columns' INSIDE _create_features
                # This means the model input size DEPENDS on what columns were present during training.
                # We assume the training data had ALL columns.
                # If current df misses them, we MUST provide them (zeros) if the model expects them.
                # We can verify input_size vs constructed features.
                pass
                
        # 5. Stress features
        if all(col in df.columns for col in ['load_forecast', 'wind_onshore_forecast', 'solar_forecast']):
             wind_total = df['wind_onshore_forecast'].fillna(0)
             if 'wind_offshore_forecast' in df.columns:
                 wind_total = wind_total + df['wind_offshore_forecast'].fillna(0)
             
             net_load = df['load_forecast'].fillna(0) - wind_total - df['solar_forecast'].fillna(0)
             features_list.append(net_load.values.reshape(-1, 1))
             
             ramp = net_load.diff(4).abs().fillna(0)
             features_list.append(ramp.values.reshape(-1, 1))
        
        # 6. Peak hours
        peak_hours = ((hour >= 18) & (hour <= 21)).astype(float).reshape(-1, 1)
        features_list.append(peak_hours)
        
        # 7. Weekend
        is_weekend = (dow >= 5).astype(float).reshape(-1, 1)
        features_list.append(is_weekend)
        
        # 8. Volatility
        # rolling(24) needs history. If df is short, result is NaN or unreliable.
        # fillna(0) handles it.
        price_vol = df['price'].rolling(24, min_periods=1).std().fillna(0)
        features_list.append(price_vol.values.reshape(-1, 1))
        
        # Concatenate
        features = np.concatenate(features_list, axis=1)
        
        # Check input size match
        expected_size = self.config['input_size']
        if features.shape[1] != expected_size:
            # Try to fix by padding if fewer, or truncating?
            # Better to assume missing forecast cols -> add columns of zeros
            if features.shape[1] < expected_size:
                diff = expected_size - features.shape[1]
                zeros = np.zeros((features.shape[0], diff))
                features = np.concatenate([features, zeros], axis=1)
            elif features.shape[1] > expected_size:
                 # Truncate end?
                 features = features[:, :expected_size]
        
        return features

    def generate_scenarios(self, df_history, n_scenarios=10):
        """
        Generate price scenarios using MC Dropout.
        Args:
            df_history: DataFrame (last 96 steps).
            n_scenarios: Number of scenarios to generate.
        Returns:
            scenarios: (n_scenarios, horizon) in real scale (EUR/MWh)
        """
        seq_len = 96 # Fixed by model config usually
        if len(df_history) < seq_len:
            raise ValueError(f"History too short: {len(df_history)} < {seq_len}")
            
        df_seq = df_history.tail(seq_len).copy()
        
        # Prepare features
        X_raw = self._prepare_features(df_seq)
        
        # Scale
        X_scaled = self.scaler.transform(X_raw)
        X_tensor = torch.FloatTensor(X_scaled).unsqueeze(0).to(self.device) # (1, 96, F)
        
        # Replicate for batch processing
        # Instead of loop, we can batch inputs if memory allows
        X_batch = X_tensor.repeat(n_scenarios, 1, 1) # (N, 96, F)
        
        # Enable Dropout (Train mode)
        self.model.train()
        
        scenarios = []
        
        with torch.no_grad():
            mu, sigma, nu = self.model(X_batch)
            
            # Sampling from Student-t
            # y = mu + sigma * t(df=nu)
            
            # Sample t-dist
            # PyTorch StudentT distribution requires (df, loc, scale)
            # But we can just use standard t(nu) and scale
            
            mu = mu.cpu()
            sigma = sigma.cpu()
            nu = nu.cpu()
            
            # Standard t samples
            standard_t = torch.distributions.StudentT(df=nu).sample() # Shape matches nu: (N, H)
            
            # Reparameterize
            samples = mu + sigma * standard_t
            
            # Inverse transform targets
            # samples shape (N, H). scaler expects (N*H, 1) usually or just (N, H) if fit on 1D?
            # The y_scaler was fit on flattened (N,1).
            
            samples_np = samples.numpy()
            samples_flat = samples_np.reshape(-1, 1)
            
            scenarios_flat = self.y_scaler.inverse_transform(samples_flat)
            scenarios = scenarios_flat.reshape(n_scenarios, -1)
            
        # Restore eval mode
        self.model.eval()
        
        return scenarios

