#!/usr/bin/env python3
"""
lstm_price_forecasting.py

Modèle LSTM pour prédiction prix day-ahead avec incertitude.
Prédit: μ(t) et σ(t) pour chaque timestep.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from datetime import datetime
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def _load_model(self, model_path):
    """Charge le modèle sauvegardé."""
    import sys
    sys.path.insert(0, r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT")
    from common.LSTM import LSTMPriceForecasterStudentT
# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

# Data
CSV_PATH = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_with_forecasts_ML.csv"

# Model
SEQUENCE_LENGTH = 96  # 1 jour de contexte (96 × 15min)
FORECAST_HORIZON = 96  # Prédire 1 jour ahead (96 × 15min)
LSTM_HIDDEN_SIZE = 128
LSTM_NUM_LAYERS = 2
DROPOUT = 0.2

# Training
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
# TEST_RATIO = 0.15 (automatique)

# Output
MODEL_DIR = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\models"
RESULTS_DIR = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\results"

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ═══════════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class PriceDataset(Dataset):
    """
    Dataset pour séquences temporelles de prix.
    
    Features:
        - 5 prix passés (lags)
        - Heure de la journée (sin/cos)
        - Jour de la semaine (sin/cos)
        - Load forecast (si disponible)
        - Wind forecast (si disponible)
        - Solar forecast (si disponible)
    
    Target:
        - Prix futur (96 timesteps)
    """
    
    def __init__(self, df, sequence_length=96, forecast_horizon=96, scaler=None):
        """
        Args:
            df: DataFrame avec colonnes [datetime, price, hour, load_forecast, ...]
            sequence_length: Longueur historique (timesteps)
            forecast_horizon: Horizon de prédiction (timesteps)
            scaler: StandardScaler (None = créer nouveau)
        """
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        
        # Créer features
        self.features, self.targets = self._create_features(df)
        
        # Normalisation
        if scaler is None:
            self.scaler = StandardScaler()
            self.features = self.scaler.fit_transform(self.features)
        else:
            self.scaler = scaler
            self.features = self.scaler.transform(self.features)
        
        # Créer séquences
        self.X, self.y = self._create_sequences()
        
        print(f"Dataset créé: {len(self.X)} séquences")
        print(f"  X shape: {self.X.shape}")
        print(f"  y shape: {self.y.shape}")
    
    def _create_features(self, df):
        """Crée features et targets depuis DataFrame."""
        
        features_list = []
        
        # 1. Prix (feature principale)
        features_list.append(df['price'].values.reshape(-1, 1))
        
        # 2. Lags (5 derniers prix)
        for lag in [1, 2, 3, 4, 5]:
            lagged = df['price'].shift(lag).bfill().values.reshape(-1, 1)
            features_list.append(lagged)
        
        # 3. Temps (encodage cyclique)
        hour = df['hour'].values
        hour_sin = np.sin(2 * np.pi * hour / 24).reshape(-1, 1)
        hour_cos = np.cos(2 * np.pi * hour / 24).reshape(-1, 1)
        features_list.extend([hour_sin, hour_cos])
        
        # Jour de la semaine
        df['dayofweek'] = pd.to_datetime(df['datetime']).dt.dayofweek
        dow = df['dayofweek'].values
        dow_sin = np.sin(2 * np.pi * dow / 7).reshape(-1, 1)
        dow_cos = np.cos(2 * np.pi * dow / 7).reshape(-1, 1)
        features_list.extend([dow_sin, dow_cos])
        
        # 4. Forecasts (si disponibles)
        if 'load_forecast' in df.columns:
            features_list.append(df['load_forecast'].fillna(0).values.reshape(-1, 1))
        
        if 'wind_onshore_forecast' in df.columns:
            features_list.append(df['wind_onshore_forecast'].fillna(0).values.reshape(-1, 1))
        
        if 'wind_offshore_forecast' in df.columns:
            features_list.append(df['wind_offshore_forecast'].fillna(0).values.reshape(-1, 1))
        
        if 'solar_forecast' in df.columns:
            features_list.append(df['solar_forecast'].fillna(0).values.reshape(-1, 1))
        
        # Combiner
        features = np.concatenate(features_list, axis=1)
        targets = df['price'].values
        
        return features, targets
    
    def _create_sequences(self):
        """Crée séquences (X, y) pour LSTM."""
        
        X, y = [], []
        
        total_length = self.sequence_length + self.forecast_horizon
        
        for i in range(len(self.features) - total_length + 1):
            # Input: sequence_length timesteps
            X.append(self.features[i:i + self.sequence_length])
            
            # Target: forecast_horizon timesteps de prix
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
# MODEL LSTM
# ═══════════════════════════════════════════════════════════════════════════════

class LSTMPriceForecaster(nn.Module):
    """
    LSTM pour prédiction prix avec estimation d'incertitude.
    
    Output:
        - μ(t): Valeur attendue (mean)
        - σ(t): Incertitude (std dev)
    """
    
    def __init__(self, input_size, hidden_size, num_layers, forecast_horizon, dropout=0.2):
        super(LSTMPriceForecaster, self).__init__()
        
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
        
        # Output layers (pour μ et σ)
        self.fc_mu = nn.Linear(hidden_size, forecast_horizon)
        self.fc_sigma = nn.Linear(hidden_size, forecast_horizon)
        
        # Activation pour σ (toujours positif)
        self.softplus = nn.Softplus()
    
    def forward(self, x):
        """
        Args:
            x: (batch, sequence_length, input_size)
        
        Returns:
            mu: (batch, forecast_horizon) - valeur attendue
            sigma: (batch, forecast_horizon) - écart-type
        """
        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Utiliser dernier hidden state
        last_hidden = h_n[-1]  # (batch, hidden_size)
        
        # Prédire μ et σ
        mu = self.fc_mu(last_hidden)  # (batch, forecast_horizon)
        sigma = self.softplus(self.fc_sigma(last_hidden)) + 1e-6  # Toujours > 0
        
        return mu, sigma


# ═══════════════════════════════════════════════════════════════════════════════
# LOSS FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════

def gaussian_nll_loss(mu, sigma, target):
    """
    Negative Log-Likelihood Gaussienne.
    
    Encourage:
        - μ proche de target
        - σ bien calibré (ni trop grand ni trop petit)
    
    Args:
        mu: Prédiction mean (batch, horizon)
        sigma: Prédiction std (batch, horizon)
        target: Valeurs réelles (batch, horizon)
    
    Returns:
        Loss scalaire
    """
    # NLL = 0.5 * (log(2π) + log(σ²) + (y - μ)² / σ²)
    loss = 0.5 * (torch.log(2 * np.pi * sigma**2) + (target - mu)**2 / sigma**2)
    return loss.mean()


# ═══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, val_loader, epochs, lr, device):
    """Entraîne le modèle LSTM."""
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    train_losses = []
    val_losses = []
    
    best_val_loss = float('inf')
    best_model_state = None
    
    print("\n" + "="*80)
    print("ENTRAÎNEMENT")
    print("="*80)
    
    for epoch in range(epochs):
        # TRAIN
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            
            mu, sigma = model(batch_X)
            loss = gaussian_nll_loss(mu, sigma, batch_y)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # VALIDATION
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                
                mu, sigma = model(batch_X)
                loss = gaussian_nll_loss(mu, sigma, batch_y)
                
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        # Scheduler
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        if new_lr != old_lr:
            print(f"   → Learning rate réduit: {old_lr:.6f} → {new_lr:.6f}")
        
        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
        
        # Log
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_loss:.4f} - "
                  f"Val Loss: {val_loss:.4f}")
    
    # Restaurer meilleur modèle
    model.load_state_dict(best_model_state)
    
    print(f"\n✓ Meilleur Val Loss: {best_val_loss:.4f}")
    
    return model, train_losses, val_losses


# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_model(model, test_loader, device, scaler):
    """Évalue le modèle sur test set."""
    
    model.eval()
    
    all_mu = []
    all_sigma = []
    all_targets = []
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            
            mu, sigma = model(batch_X)
            
            all_mu.append(mu.cpu().numpy())
            all_sigma.append(sigma.cpu().numpy())
            all_targets.append(batch_y.numpy())
    
    # Concatener
    mu_pred = np.concatenate(all_mu, axis=0)
    sigma_pred = np.concatenate(all_sigma, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    
    # Metrics
    mae = np.mean(np.abs(mu_pred - targets))
    rmse = np.sqrt(np.mean((mu_pred - targets)**2))
    
    # Calibration: % points dans [μ - 2σ, μ + 2σ]
    lower = mu_pred - 2 * sigma_pred
    upper = mu_pred + 2 * sigma_pred
    in_interval = ((targets >= lower) & (targets <= upper)).astype(float)
    calibration_95 = in_interval.mean() * 100
    
    print("\n" + "="*80)
    print("RÉSULTATS TEST")
    print("="*80)
    print(f"MAE: {mae:.2f} EUR/MWh")
    print(f"RMSE: {rmse:.2f} EUR/MWh")
    print(f"Calibration 95% CI: {calibration_95:.1f}% (target: 95%)")
    print(f"σ moyen: {sigma_pred.mean():.2f} EUR/MWh")
    print(f"σ min/max: {sigma_pred.min():.2f} / {sigma_pred.max():.2f}")
    
    return mu_pred, sigma_pred, targets, {
        'mae': mae,
        'rmse': rmse,
        'calibration_95': calibration_95,
        'sigma_mean': sigma_pred.mean()
    }


def plot_results(mu_pred, sigma_pred, targets, save_path):
    """Visualise prédictions vs réalité."""
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    
    # Échantillon: 500 premiers points
    n_plot = min(500, len(mu_pred))
    timesteps = range(n_plot)
    
    # 1. Prédiction vs Réalité
    axes[0].plot(timesteps, targets[:n_plot].flatten(), 'b-', label='Réel', alpha=0.7, linewidth=1)
    axes[0].plot(timesteps, mu_pred[:n_plot].flatten(), 'r-', label='Prédit (μ)', alpha=0.7, linewidth=1)
    axes[0].fill_between(
        timesteps,
        (mu_pred[:n_plot] - 2*sigma_pred[:n_plot]).flatten(),
        (mu_pred[:n_plot] + 2*sigma_pred[:n_plot]).flatten(),
        color='red', alpha=0.2, label='95% CI'
    )
    axes[0].set_ylabel('Prix (EUR/MWh)', fontsize=11)
    axes[0].set_title('Prédiction Prix avec Intervalle de Confiance 95%', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 2. Erreur
    error = (mu_pred - targets).flatten()
    axes[1].plot(timesteps, error[:n_plot], 'g-', alpha=0.7, linewidth=1)
    axes[1].axhline(y=0, color='black', linestyle='--', linewidth=0.5)
    axes[1].fill_between(timesteps, -2*sigma_pred[:n_plot].flatten(), 2*sigma_pred[:n_plot].flatten(), 
                         color='green', alpha=0.2)
    axes[1].set_ylabel('Erreur (EUR/MWh)', fontsize=11)
    axes[1].set_title('Erreur de Prédiction', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    # 3. σ(t) dans le temps
    axes[2].plot(timesteps, sigma_pred[:n_plot].flatten(), 'purple', linewidth=1.5)
    axes[2].set_ylabel('σ(t) (EUR/MWh)', fontsize=11)
    axes[2].set_xlabel('Timestep', fontsize=11)
    axes[2].set_title('Incertitude Prédite σ(t)', fontsize=12)
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Graphique sauvegardé: {save_path}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("="*80)
    print("LSTM PRICE FORECASTING WITH UNCERTAINTY")
    print("="*80)
    print(f"Device: {DEVICE}")
    
    # Créer dossiers
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # 1. CHARGER DATA
    print("\n[1/6] Chargement données...")
    df = pd.read_csv(CSV_PATH)
    df['datetime'] = pd.to_datetime(df['datetime'])
    print(f"✓ {len(df):,} enregistrements chargés")
    
    # 2. CRÉER DATASETS
    print("\n[2/6] Création datasets...")
    
    # Split temporal (pas de shuffle!)
    n_total = len(df)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)
    
    df_train = df.iloc[:n_train]
    df_val = df.iloc[n_train:n_train + n_val]
    df_test = df.iloc[n_train + n_val:]
    
    print(f"Train: {len(df_train):,} ({TRAIN_RATIO:.0%})")
    print(f"Val: {len(df_val):,} ({VAL_RATIO:.0%})")
    print(f"Test: {len(df_test):,} ({1-TRAIN_RATIO-VAL_RATIO:.0%})")
    
    # Créer datasets
    train_dataset = PriceDataset(df_train, SEQUENCE_LENGTH, FORECAST_HORIZON, scaler=None)
    val_dataset = PriceDataset(df_val, SEQUENCE_LENGTH, FORECAST_HORIZON, scaler=train_dataset.scaler)
    test_dataset = PriceDataset(df_test, SEQUENCE_LENGTH, FORECAST_HORIZON, scaler=train_dataset.scaler)
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 3. CRÉER MODEL
    print("\n[3/6] Création modèle...")
    input_size = train_dataset.X.shape[2]
    
    model = LSTMPriceForecaster(
        input_size=input_size,
        hidden_size=LSTM_HIDDEN_SIZE,
        num_layers=LSTM_NUM_LAYERS,
        forecast_horizon=FORECAST_HORIZON,
        dropout=DROPOUT
    ).to(DEVICE)
    
    print(f"✓ Modèle créé")
    print(f"   Input size: {input_size}")
    print(f"   Hidden size: {LSTM_HIDDEN_SIZE}")
    print(f"   Num layers: {LSTM_NUM_LAYERS}")
    print(f"   Output: μ(t), σ(t) pour {FORECAST_HORIZON} timesteps")
    
    # 4. ENTRAÎNER
    print("\n[4/6] Entraînement...")
    model, train_losses, val_losses = train_model(
        model, train_loader, val_loader, EPOCHS, LEARNING_RATE, DEVICE
    )
    
    # 5. ÉVALUER
    print("\n[5/6] Évaluation...")
    mu_pred, sigma_pred, targets, metrics = evaluate_model(
        model, test_loader, DEVICE, train_dataset.scaler
    )
    
    # 6. SAUVEGARDER
    print("\n[6/6] Sauvegarde...")
    
    # Modèle
    model_path = os.path.join(MODEL_DIR, f"lstm_price_forecaster_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler': train_dataset.scaler,
        'config': {
            'input_size': input_size,
            'hidden_size': LSTM_HIDDEN_SIZE,
            'num_layers': LSTM_NUM_LAYERS,
            'forecast_horizon': FORECAST_HORIZON,
            'dropout': DROPOUT
        },
        'metrics': metrics
    }, model_path)
    print(f"✓ Modèle sauvegardé: {model_path}")
    
    # Graphiques
    plot_path = os.path.join(RESULTS_DIR, f"lstm_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    plot_results(mu_pred, sigma_pred, targets, plot_path)
    
    print("\n" + "="*80)
    print("✅ ENTRAÎNEMENT TERMINÉ!")
    print("="*80)
    print(f"\n📊 Performance:")
    print(f"   MAE: {metrics['mae']:.2f} EUR/MWh")
    print(f"   RMSE: {metrics['rmse']:.2f} EUR/MWh")
    print(f"   Calibration 95%: {metrics['calibration_95']:.1f}%")
    print(f"\n📁 Fichiers:")
    print(f"   Modèle: {model_path}")
    print(f"   Graphiques: {plot_path}")


if __name__ == "__main__":
    main()