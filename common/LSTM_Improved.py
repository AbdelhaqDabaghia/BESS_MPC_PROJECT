#!/usr/bin/env python3
"""
LSTM Price Forecasting with Student-t Uncertainty
Version finale optimisée pour performance

Student-t avantages:
  - Queues lourdes → capture les pics de prix
  - ν petit → plus robuste aux outliers
  - ν → ∞ → converge vers Gaussienne
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from datetime import datetime
import os

# ═══════════════════════════════════════════════════════════════════════════════
# RTX 5070 (sm_120) - PyTorch Nightly cu128
# ═══════════════════════════════════════════════════════════════════════════════
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
print("✅ RTX 5070 - CUDA + cuDNN activés")
# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

# Data
CSV_PATH = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_with_forecasts_ML.csv"

# Model (anti-overfitting)
SEQUENCE_LENGTH = 96
FORECAST_HORIZON = 96
LSTM_HIDDEN_SIZE = 64      # Réduit
LSTM_NUM_LAYERS = 1        # Réduit
DROPOUT = 0.5              # Augmenté

# Training
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.0005     # Réduit
WEIGHT_DECAY = 1e-3        # Augmenté
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15

# Régularisation
NU_PRIOR = 10.0
LAMBDA_NU = 1e-2
SIGMA_MIN = 0.5            # Augmenté

# Output
MODEL_DIR = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\models"
RESULTS_DIR = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\results"

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class PriceDataset(Dataset):
    """Dataset pour séquences temporelles de prix."""
    
    def __init__(self, df, sequence_length=96, forecast_horizon=96, scaler=None, y_scaler=None):
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        
        # Créer features et targets
        self.features, self.targets = self._create_features(df)
        
        # Normalisation X
        if scaler is None:
            self.scaler = StandardScaler()
            self.features = self.scaler.fit_transform(self.features)
        else:
            self.scaler = scaler
            self.features = self.scaler.transform(self.features)
        
        # Normalisation Y (IMPORTANT pour calibration!)
        if y_scaler is None:
            self.y_scaler = StandardScaler()
            self.targets = self.y_scaler.fit_transform(self.targets.reshape(-1, 1)).flatten()
        else:
            self.y_scaler = y_scaler
            self.targets = self.y_scaler.transform(self.targets.reshape(-1, 1)).flatten()
        
        # Créer séquences
        self.X, self.y = self._create_sequences()
        
        print(f"Dataset créé: {len(self.X)} séquences")
        print(f"  X shape: {self.X.shape}")
        print(f"  y shape: {self.y.shape}")
    
    def _create_features(self, df):
        """Crée features depuis DataFrame."""
        features_list = []
        
        # 1. Prix actuel
        features_list.append(df['price'].values.reshape(-1, 1))
        
        # 2. Lags prix
        for lag in [1, 2, 3, 4, 5]:
            lagged = df['price'].shift(lag).bfill().values.reshape(-1, 1)
            features_list.append(lagged)
        
        # 3. Encodage temporel cyclique
        hour = df['hour'].values
        hour_sin = np.sin(2 * np.pi * hour / 24).reshape(-1, 1)
        hour_cos = np.cos(2 * np.pi * hour / 24).reshape(-1, 1)
        features_list.extend([hour_sin, hour_cos])
        
        # Jour de la semaine
        df = df.copy()
        df['dayofweek'] = pd.to_datetime(df['datetime']).dt.dayofweek
        dow = df['dayofweek'].values
        dow_sin = np.sin(2 * np.pi * dow / 7).reshape(-1, 1)
        dow_cos = np.cos(2 * np.pi * dow / 7).reshape(-1, 1)
        features_list.extend([dow_sin, dow_cos])
        
        # 4. Forecasts ENTSO-E
        if 'load_forecast' in df.columns:
            features_list.append(df['load_forecast'].fillna(0).values.reshape(-1, 1))
        
        if 'wind_onshore_forecast' in df.columns:
            features_list.append(df['wind_onshore_forecast'].fillna(0).values.reshape(-1, 1))
        
        if 'wind_offshore_forecast' in df.columns:
            features_list.append(df['wind_offshore_forecast'].fillna(0).values.reshape(-1, 1))
        
        if 'solar_forecast' in df.columns:
            features_list.append(df['solar_forecast'].fillna(0).values.reshape(-1, 1))
        
        # 5. Features stress marché
        if all(col in df.columns for col in ['load_forecast', 'wind_onshore_forecast', 'solar_forecast']):
            # Net Load
            wind_total = df['wind_onshore_forecast'].fillna(0)
            if 'wind_offshore_forecast' in df.columns:
                wind_total = wind_total + df['wind_offshore_forecast'].fillna(0)
            net_load = df['load_forecast'].fillna(0) - wind_total - df['solar_forecast'].fillna(0)
            features_list.append(net_load.values.reshape(-1, 1))
            
            # Ramp (variation sur 1h = 4 pas)
            ramp = net_load.diff(4).abs().fillna(0)
            features_list.append(ramp.values.reshape(-1, 1))
        
        # 6. Peak hours indicator (18h-21h)
        peak_hours = ((hour >= 18) & (hour <= 21)).astype(float).reshape(-1, 1)
        features_list.append(peak_hours)
        
        # 7. Weekend indicator
        is_weekend = (dow >= 5).astype(float).reshape(-1, 1)
        features_list.append(is_weekend)
        
        # 8. Rolling volatility (6h = 24 pas)
        price_vol = df['price'].rolling(24, min_periods=1).std().fillna(0)
        features_list.append(price_vol.values.reshape(-1, 1))
        
        features = np.concatenate(features_list, axis=1)
        targets = df['price'].values
        
        return features, targets
    
    def _create_sequences(self):
        """Crée séquences (X, y) pour LSTM."""
        X, y = [], []
        total_length = self.sequence_length + self.forecast_horizon
        
        for i in range(len(self.features) - total_length + 1):
            X.append(self.features[i:i + self.sequence_length])
            y.append(self.targets[i + self.sequence_length:i + total_length])
        
        return np.array(X), np.array(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return (
            torch.FloatTensor(self.X[idx]),
            torch.FloatTensor(self.y[idx])
        )


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL LSTM AVEC STUDENT-T
# ═══════════════════════════════════════════════════════════════════════════════

class LSTMPriceForecasterStudentT(nn.Module):
    """
    LSTM pour prédiction prix avec distribution Student-t.
    
    Output:
        - μ(t): Valeur attendue (location)
        - σ(t): Échelle (scale)
        - ν: Degrés de liberté (un seul par forecast, plus stable)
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
        
        # Batch normalization pour stabilité
        self.bn = nn.BatchNorm1d(hidden_size)
        
        # Output layers
        self.fc_mu = nn.Linear(hidden_size, forecast_horizon)
        self.fc_sigma = nn.Linear(hidden_size, forecast_horizon)
        self.fc_nu = nn.Linear(hidden_size, 1)  # Un seul ν par forecast
        
        self.softplus = nn.Softplus()
        
       
        def _init_weights(self):
            """Initialisation des poids pour meilleure convergence."""
            for name, param in self.named_parameters():
                if 'weight' in name and 'lstm' not in name and param.dim() >= 2:
                    nn.init.xavier_uniform_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)
    
    def forward(self, x):
        """
        Args:
            x: (batch, sequence_length, input_size)
        
        Returns:
            mu: (batch, forecast_horizon)
            sigma: (batch, forecast_horizon) - scale (> SIGMA_MIN)
            nu: (batch, forecast_horizon) - degrés de liberté (> 2)
        """
        batch_size = x.size(0)
        
        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Dernier hidden state + batch norm
        last_hidden = h_n[-1]  # (batch, hidden_size)
        last_hidden = self.bn(last_hidden)
        
        # Prédire μ, σ, ν
        mu = self.fc_mu(last_hidden)
        
        # σ avec floor minimum
        sigma = self.softplus(self.fc_sigma(last_hidden)) + SIGMA_MIN
        
        # ν unique par forecast (plus stable)
        nu = self.softplus(self.fc_nu(last_hidden)) + 2.0  # (B, 1)
        nu = nu.repeat(1, self.forecast_horizon)  # (B, H)
        
        return mu, sigma, nu


# ═══════════════════════════════════════════════════════════════════════════════
# LOSS FUNCTION - STUDENT-T NLL
# ═══════════════════════════════════════════════════════════════════════════════

def student_t_nll_loss(mu, sigma, nu, target):
    """
    Negative Log-Likelihood Student-t avec régularisation.
    """
    half_nu = nu / 2.0
    half_nu_plus_1 = (nu + 1.0) / 2.0
    
    # Log-likelihood Student-t
    log_gamma_term = torch.lgamma(half_nu_plus_1) - torch.lgamma(half_nu)
    log_scale_term = -0.5 * torch.log(nu * np.pi * sigma**2)
    z_squared = (target - mu)**2 / (nu * sigma**2)
    log_density_term = -half_nu_plus_1 * torch.log(1.0 + z_squared)
    
    log_likelihood = log_gamma_term + log_scale_term + log_density_term
    nll = -log_likelihood.mean()
    
    # Régularisation ν vers prior
    nu_penalty = LAMBDA_NU * torch.mean((nu - NU_PRIOR)**2)
    
    # Régularisation σ (évite σ → 0 ou σ → ∞)
    sigma_penalty = 1e-3 * torch.mean((sigma - 1.0)**2)
    
    return nll + nu_penalty + sigma_penalty


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, val_loader, epochs, lr, device):
    """Entraîne le modèle LSTM Student-t."""
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=7, min_lr=1e-6
    )
    
    train_losses = []
    val_losses = []
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    early_stop_patience = 15
    
    print("\n" + "="*80)
    print("ENTRAÎNEMENT (Student-t Distribution)")
    print("="*80)
    print(f"Optimizer: AdamW (lr={lr}, weight_decay={WEIGHT_DECAY})")
    print(f"Régularisation: ν_prior={NU_PRIOR}, λ_ν={LAMBDA_NU}, σ_min={SIGMA_MIN}")
    print()
    
    for epoch in range(epochs):
        # ═══ TRAIN ═══
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            
            mu, sigma, nu = model(batch_X)
            loss = student_t_nll_loss(mu, sigma, nu, batch_y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # ═══ VALIDATION ═══
        model.eval()
        val_loss = 0.0
        val_nu_mean = 0.0
        val_sigma_mean = 0.0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                
                mu, sigma, nu = model(batch_X)
                loss = student_t_nll_loss(mu, sigma, nu, batch_y)
                
                val_loss += loss.item()
                val_nu_mean += nu.mean().item()
                val_sigma_mean += sigma.mean().item()
        
        val_loss /= len(val_loader)
        val_nu_mean /= len(val_loader)
        val_sigma_mean /= len(val_loader)
        val_losses.append(val_loss)
        
        # Scheduler
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Log
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} | "
                  f"Train: {train_loss:7.4f} | "
                  f"Val: {val_loss:7.4f} | "
                  f"ν: {val_nu_mean:5.2f} | "
                  f"σ: {val_sigma_mean:5.3f}")
        
        if new_lr != old_lr:
            print(f"   → Learning rate: {old_lr:.6f} → {new_lr:.6f}")
        
        # Early stopping check
        if patience_counter >= early_stop_patience:
            print(f"\n⚠️  Early stopping at epoch {epoch+1} (patience={early_stop_patience})")
            break
    
    # Restaurer meilleur modèle
    model.load_state_dict(best_model_state)
    print(f"\n✓ Meilleur Val Loss: {best_val_loss:.4f}")
    
    return model, train_losses, val_losses


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_model(model, test_loader, device, scaler, y_scaler):
    """Évalue le modèle Student-t sur test set."""
    
    model.eval()
    
    all_mu = []
    all_sigma = []
    all_nu = []
    all_targets = []
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            
            mu, sigma, nu = model(batch_X)
            
            all_mu.append(mu.cpu().numpy())
            all_sigma.append(sigma.cpu().numpy())
            all_nu.append(nu.cpu().numpy())
            all_targets.append(batch_y.numpy())
    
    # Concatener
    mu_pred = np.concatenate(all_mu, axis=0)
    sigma_pred = np.concatenate(all_sigma, axis=0)
    nu_pred = np.concatenate(all_nu, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    
    # Inverse transform vers échelle réelle (EUR/MWh)
    mu_pred_real = y_scaler.inverse_transform(mu_pred.reshape(-1, 1)).reshape(mu_pred.shape)
    targets_real = y_scaler.inverse_transform(targets.reshape(-1, 1)).reshape(targets.shape)
    sigma_pred_real = sigma_pred * y_scaler.scale_[0]  # σ se rescale multiplicativement
    
    # ═══ METRICS ═══
    mae = np.mean(np.abs(mu_pred_real - targets_real))
    rmse = np.sqrt(np.mean((mu_pred_real - targets_real)**2))
    
    # Calibration Student-t 95% CI (vectorisé)
    from scipy import stats
    
    nu_clamped = np.clip(nu_pred, 2.5, 100)
    t_vals = stats.t.ppf(0.975, df=nu_clamped)
    
    lower = mu_pred_real - t_vals * sigma_pred_real
    upper = mu_pred_real + t_vals * sigma_pred_real
    in_interval = (targets_real >= lower) & (targets_real <= upper)
    calibration_95 = in_interval.mean() * 100
    
    # Calibration par horizon
    horizons = [0, 11, 23, 47, 95]  # H+1, H+12, H+24, H+48, H+96
    calib_by_horizon = {}
    for h in horizons:
        if h < mu_pred.shape[1]:
            in_h = in_interval[:, h].mean() * 100
            calib_by_horizon[f"H+{h+1}"] = in_h
    
    # ═══ PRINT RESULTS ═══
    print("\n" + "="*80)
    print("RÉSULTATS TEST (Student-t)")
    print("="*80)
    print(f"\n📊 Métriques principales:")
    print(f"   MAE:  {mae:.2f} EUR/MWh")
    print(f"   RMSE: {rmse:.2f} EUR/MWh")
    print(f"   Calibration 95% CI: {calibration_95:.1f}% (target: 95%)")
    
    print(f"\n📈 Paramètres de distribution:")
    print(f"   σ moyen: {sigma_pred_real.mean():.2f} EUR/MWh")
    print(f"   σ min/max: {sigma_pred_real.min():.2f} / {sigma_pred_real.max():.2f}")
    print(f"   ν moyen: {nu_pred.mean():.2f}")
    print(f"   ν min/max: {nu_pred.min():.2f} / {nu_pred.max():.2f}")
    
    print(f"\n📍 Calibration par horizon:")
    for h, c in calib_by_horizon.items():
        status = "✓" if 90 <= c <= 99 else "⚠️"
        print(f"   {h}: {c:.1f}% {status}")
    
    return mu_pred_real, sigma_pred_real, nu_pred, targets_real, {
        'mae': mae,
        'rmse': rmse,
        'calibration_95': calibration_95,
        'sigma_mean': sigma_pred_real.mean(),
        'nu_mean': nu_pred.mean(),
        'calib_by_horizon': calib_by_horizon
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTTING
# ═══════════════════════════════════════════════════════════════════════════════

def plot_results(mu_pred, sigma_pred, nu_pred, targets, save_path):
    """Visualise prédictions Student-t vs réalité."""
    from scipy import stats
    
    fig, axes = plt.subplots(4, 1, figsize=(16, 14))
    
    n_plot = min(500, len(mu_pred))
    timesteps = range(n_plot)
    
    # Calculer 95% CI Student-t
    lower_95 = np.zeros(n_plot)
    upper_95 = np.zeros(n_plot)
    for i in range(n_plot):
        m, s, n = mu_pred[i, 0], sigma_pred[i, 0], max(nu_pred[i, 0], 2.5)
        t_val = stats.t.ppf(0.975, df=n)
        lower_95[i] = m - t_val * s
        upper_95[i] = m + t_val * s
    
    # 1. Prédiction vs Réalité
    axes[0].plot(timesteps, targets[:n_plot, 0], 'b-', label='Réel', alpha=0.8, linewidth=1.2)
    axes[0].plot(timesteps, mu_pred[:n_plot, 0], 'r-', label='Prédit (μ)', alpha=0.8, linewidth=1.2)
    axes[0].fill_between(timesteps, lower_95, upper_95, color='red', alpha=0.2, label='95% CI')
    axes[0].set_ylabel('Prix (EUR/MWh)', fontsize=11)
    axes[0].set_title('Prédiction Prix avec Intervalle de Confiance 95% (Student-t)', fontsize=13, fontweight='bold')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    # 2. Erreur
    error = mu_pred[:n_plot, 0] - targets[:n_plot, 0]
    axes[1].plot(timesteps, error, 'g-', alpha=0.7, linewidth=1)
    axes[1].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[1].fill_between(timesteps, -sigma_pred[:n_plot, 0]*2, sigma_pred[:n_plot, 0]*2, 
                         color='green', alpha=0.2, label='±2σ')
    axes[1].set_ylabel('Erreur (EUR/MWh)', fontsize=11)
    axes[1].set_title('Erreur de Prédiction', fontsize=12)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    # 3. σ(t)
    axes[2].plot(timesteps, sigma_pred[:n_plot, 0], 'purple', linewidth=1.5)
    axes[2].set_ylabel('σ(t) (EUR/MWh)', fontsize=11)
    axes[2].set_title('Incertitude σ(t) - Plus grand = plus incertain', fontsize=12)
    axes[2].grid(True, alpha=0.3)
    
    # 4. ν(t)
    axes[3].plot(timesteps, nu_pred[:n_plot, 0], 'orange', linewidth=1.5)
    axes[3].axhline(y=30, color='gray', linestyle='--', linewidth=1, label='ν=30 (≈ Gaussien)')
    axes[3].axhline(y=4, color='red', linestyle='--', linewidth=1, label='ν=4 (queues lourdes)')
    axes[3].set_ylabel('ν(t)', fontsize=11)
    axes[3].set_xlabel('Timestep (15 min)', fontsize=11)
    axes[3].set_title('Degrés de Liberté ν(t) - Plus petit = queues plus lourdes', fontsize=12)
    axes[3].legend(loc='upper right')
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Graphique sauvegardé: {save_path}")
    plt.close()


def plot_training_curves(train_losses, val_losses, save_path):
    """Plot training curves."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    ax.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss (NLL)', fontsize=12)
    ax.set_title('Training Curves', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Training curves sauvegardées: {save_path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("="*80)
    print("LSTM PRICE FORECASTING WITH STUDENT-T UNCERTAINTY")
    print("="*80)
    print(f"Device: {DEVICE}")
    print(f"PyTorch version: {torch.__version__}")
    
    # Créer dossiers
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # 1. CHARGER DATA
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n[1/6] Chargement données...")
    df = pd.read_csv(CSV_PATH)
    df['datetime'] = pd.to_datetime(df['datetime'])
    print(f"✓ {len(df):,} enregistrements chargés")
    print(f"   Période: {df['datetime'].min()} → {df['datetime'].max()}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # 2. CRÉER DATASETS
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n[2/6] Création datasets...")
    
    n_total = len(df)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)
    
    df_train = df.iloc[:n_train]
    df_val = df.iloc[n_train:n_train + n_val]
    df_test = df.iloc[n_train + n_val:]
    
    print(f"Train: {len(df_train):,} ({TRAIN_RATIO:.0%})")
    print(f"Val:   {len(df_val):,} ({VAL_RATIO:.0%})")
    print(f"Test:  {len(df_test):,} ({1-TRAIN_RATIO-VAL_RATIO:.0%})")
    
    train_dataset = PriceDataset(df_train, SEQUENCE_LENGTH, FORECAST_HORIZON)
    val_dataset = PriceDataset(df_val, SEQUENCE_LENGTH, FORECAST_HORIZON,
                               scaler=train_dataset.scaler, y_scaler=train_dataset.y_scaler)
    test_dataset = PriceDataset(df_test, SEQUENCE_LENGTH, FORECAST_HORIZON,
                                scaler=train_dataset.scaler, y_scaler=train_dataset.y_scaler)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=True)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # 3. CRÉER MODEL
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n[3/6] Création modèle Student-t...")
    input_size = train_dataset.X.shape[2]
    
    model = LSTMPriceForecasterStudentT(
        input_size=input_size,
        hidden_size=LSTM_HIDDEN_SIZE,
        num_layers=LSTM_NUM_LAYERS,
        forecast_horizon=FORECAST_HORIZON,
        dropout=DROPOUT
    ).to(DEVICE)
    
    # Compter paramètres
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"✓ Modèle Student-t créé")
    print(f"   Input size: {input_size}")
    print(f"   Hidden size: {LSTM_HIDDEN_SIZE}")
    print(f"   Num layers: {LSTM_NUM_LAYERS}")
    print(f"   Dropout: {DROPOUT}")
    print(f"   Paramètres: {n_params:,}")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # 4. ENTRAÎNER
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n[4/6] Entraînement...")
    model, train_losses, val_losses = train_model(
        model, train_loader, val_loader, EPOCHS, LEARNING_RATE, DEVICE
    )
    
    # ═══════════════════════════════════════════════════════════════════════════
    # 5. ÉVALUER
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n[5/6] Évaluation...")
    mu_pred, sigma_pred, nu_pred, targets, metrics = evaluate_model(
        model, test_loader, DEVICE, train_dataset.scaler, train_dataset.y_scaler
    )
    
    # ═══════════════════════════════════════════════════════════════════════════
    # 6. SAUVEGARDER
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n[6/6] Sauvegarde...")
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Modèle
    model_path = os.path.join(MODEL_DIR, f"lstm_studentt_{timestamp}.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': train_dataset.scaler,
        'y_scaler': train_dataset.y_scaler,
        'config': {
            'input_size': input_size,
            'hidden_size': LSTM_HIDDEN_SIZE,
            'num_layers': LSTM_NUM_LAYERS,
            'forecast_horizon': FORECAST_HORIZON,
            'dropout': DROPOUT,
            'distribution': 'student_t',
            'nu_prior': NU_PRIOR,
            'sigma_min': SIGMA_MIN
        },
        'metrics': metrics
    }, model_path)
    print(f"✓ Modèle: {model_path}")
    
    # Graphiques
    plot_path = os.path.join(RESULTS_DIR, f"lstm_studentt_results_{timestamp}.png")
    plot_results(mu_pred, sigma_pred, nu_pred, targets, plot_path)
    
    curves_path = os.path.join(RESULTS_DIR, f"lstm_studentt_training_{timestamp}.png")
    plot_training_curves(train_losses, val_losses, curves_path)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # RÉSUMÉ FINAL
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "="*80)
    print("✅ ENTRAÎNEMENT TERMINÉ!")
    print("="*80)
    
    # Verdict
    mae_ok = metrics['mae'] < 25
    calib_ok = 85 <= metrics['calibration_95'] <= 99
    
    print(f"\n{'✅' if mae_ok else '⚠️'} MAE: {metrics['mae']:.2f} EUR/MWh {'(bon)' if mae_ok else '(à améliorer)'}")
    print(f"{'✅' if calib_ok else '⚠️'} Calibration: {metrics['calibration_95']:.1f}% {'(bon)' if calib_ok else '(à améliorer)'}")
    print(f"   ν moyen: {metrics['nu_mean']:.2f}")
    print(f"   σ moyen: {metrics['sigma_mean']:.2f} EUR/MWh")
    
    print(f"\n📁 Fichiers sauvegardés:")
    print(f"   {model_path}")
    print(f"   {plot_path}")
    print(f"   {curves_path}")


if __name__ == "__main__":
    main()