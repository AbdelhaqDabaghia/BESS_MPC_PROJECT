"""
═══════════════════════════════════════════════════════════════════════════════
 LSTM Day-Ahead Price Forecaster V3
 
 - Merge prices_with_forecasts_ML.csv + forecasting_features.csv
 - Feature engineering: lags, residual_load, sin/cos, rolling stats
 - Probabilistic LSTM (mu + sigma) compatible MPC-CVaR
 - Sauvegarde checkpoint AVEC feature_cols
 
 Usage:
   python train_lstm_da_v3.py
   python train_lstm_da_v3.py --prices prices_with_forecasts_ML.csv \
                               --physics forecasting_features.csv \
                               --epochs 100 --lr 0.001
═══════════════════════════════════════════════════════════════════════════════
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATA MERGE + FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════

def load_and_merge(prices_path, physics_path):
    """Merge les 2 CSV et crée toutes les features."""
    
    print("  Loading prices CSV...")
    prices_df = pd.read_csv(prices_path)
    prices_df['datetime'] = pd.to_datetime(prices_df['datetime'])
    print(f"    {len(prices_df):,} rows, cols: {list(prices_df.columns)}")
    
    print("  Loading physics CSV...")
    physics_df = pd.read_csv(physics_path)
    physics_df['datetime'] = pd.to_datetime(physics_df['datetime'])
    print(f"    {len(physics_df):,} rows, cols: {list(physics_df.columns)}")
    
    # ── Merge on datetime ──
    # prices_df a: load_forecast, wind_onshore_forecast, wind_offshore_forecast, solar_forecast
    # physics_df a: velocity, acceleration, abs_acceleration, jerk
    physics_cols = ['datetime', 'velocity', 'acceleration', 'abs_acceleration', 'jerk']
    physics_available = [c for c in physics_cols if c in physics_df.columns]
    
    df = prices_df.merge(
        physics_df[physics_available],
        on='datetime',
        how='inner'
    )
    print(f"    Merged: {len(df):,} rows")
    
    return df


def engineer_features(df):
    """
    Crée les features pour le LSTM DA.
    
    Features finales (13):
      1. price_lag_96       — prix même créneau hier
      2. price_lag_672      — prix même créneau semaine dernière
      3. price_rolling_24h  — moyenne mobile 24h
      4. price_rolling_std  — volatilité 24h
      5. residual_load      — load - wind_total - solar
      6. load_forecast
      7. wind_onshore_forecast
      8. wind_offshore_forecast
      9. solar_forecast
     10. hour_sin
     11. hour_cos
     12. dow_sin
     13. dow_cos
    """
    df = df.copy()
    df = df.sort_values('datetime').reset_index(drop=True)
    
    # ── Temporal encodings ──
    df['hour'] = df['datetime'].dt.hour + df['datetime'].dt.minute / 60.0
    df['day_of_week'] = df['datetime'].dt.dayofweek
    
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # ── Price lags ──
    df['price_lag_96'] = df['price'].shift(96)      # hier même heure
    df['price_lag_672'] = df['price'].shift(672)     # semaine dernière même heure
    
    # ── Rolling stats (24h = 96 QH) ──
    df['price_rolling_24h'] = df['price'].rolling(96, min_periods=1).mean()
    df['price_rolling_std'] = df['price'].rolling(96, min_periods=1).std().fillna(0)
    
    # ── Residual load (vrai driver du merit order) ──
    wind_total = df.get('wind_onshore_forecast', 0)
    if isinstance(wind_total, int):
        wind_total = 0
    wind_off = df.get('wind_offshore_forecast', 0)
    if isinstance(wind_off, int):
        wind_off = 0
    solar = df.get('solar_forecast', 0)
    if isinstance(solar, int):
        solar = 0
    load = df.get('load_forecast', 0)
    if isinstance(load, int):
        load = 0
        
    df['residual_load'] = load - wind_total - wind_off - solar
    
    # ── Feature list ──
    feature_cols = [
        'price_lag_96',
        'price_lag_672',
        'price_rolling_24h',
        'price_rolling_std',
        'residual_load',
        'load_forecast',
        'wind_onshore_forecast',
        'wind_offshore_forecast',
        'solar_forecast',
        'hour_sin',
        'hour_cos',
        'dow_sin',
        'dow_cos',
    ]
    
    # Vérifier que toutes les colonnes existent
    available = [c for c in feature_cols if c in df.columns]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print(f"  ⚠️ Missing cols (skipped): {missing}")
    feature_cols = available
    
    # Drop NaN (à cause des lags)
    df = df.dropna(subset=feature_cols + ['price']).reset_index(drop=True)
    
    print(f"  Features ({len(feature_cols)}): {feature_cols}")
    print(f"  Rows après cleanup: {len(df):,}")
    
    return df, feature_cols


# ═══════════════════════════════════════════════════════════════════════════════
# 2. SEQUENCE CREATION
# ═══════════════════════════════════════════════════════════════════════════════

def create_sequences(df, feature_cols, seq_length=96, forecast_horizon=96):
    """
    Crée les séquences X (features) et y (target prix futurs).
    
    X: (n_samples, seq_length, n_features) — 96 QH passées = 24h d'historique
    y: (n_samples, forecast_horizon)        — 96 QH futures = 24h de prédiction
    """
    features = df[feature_cols].values
    prices = df['price'].values
    
    # Handle NaN/Inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    prices = np.nan_to_num(prices, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Scale features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Prix stats pour denormalisation
    price_mean = prices.mean()
    price_std = prices.std()
    
    # Build sequences
    total_len = seq_length + forecast_horizon
    X, y = [], []
    
    for i in range(len(features_scaled) - total_len + 1):
        X.append(features_scaled[i:i + seq_length])
        y.append(prices[i + seq_length:i + total_len])
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"  Séquences: X={X.shape}, y={y.shape}")
    print(f"  Prix: mean={price_mean:.1f}, std={price_std:.1f}")
    
    return X, y, scaler, price_mean, price_std


# ═══════════════════════════════════════════════════════════════════════════════
# 3. DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class PriceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ═══════════════════════════════════════════════════════════════════════════════
# 4. MODEL — Probabilistic LSTM (mu + sigma)
# ═══════════════════════════════════════════════════════════════════════════════

class DALSTMv3(nn.Module):
    """
    LSTM probabiliste pour prédiction prix DA.
    Output: mu (prix moyen) + sigma (incertitude)
    Compatible MPC-CVaR: sigma permet de générer des scénarios.
    """
    
    def __init__(self, input_size, hidden_size=128, num_layers=2,
                 forecast_horizon=96, dropout=0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True
        )
        
        # Dropout between LSTM and FC
        self.dropout = nn.Dropout(dropout)
        
        # Output heads
        self.fc_mu = nn.Linear(hidden_size, forecast_horizon)
        self.fc_sigma = nn.Linear(hidden_size, forecast_horizon)
    
    def forward(self, x):
        """
        x: (batch, seq_len, input_size)
        Returns: mu (batch, 96), sigma (batch, 96)
        """
        lstm_out, _ = self.lstm(x)
        last_hidden = self.dropout(lstm_out[:, -1, :])
        
        mu = self.fc_mu(last_hidden)
        sigma = F.softplus(self.fc_sigma(last_hidden)) + 1e-4  # > 0 garanti
        
        return mu, sigma


# ═══════════════════════════════════════════════════════════════════════════════
# 5. LOSS — Gaussian NLL (mieux que MSE pour modèle probabiliste)
# ═══════════════════════════════════════════════════════════════════════════════

def gaussian_nll_loss(mu, sigma, target):
    """
    Negative log-likelihood gaussien.
    Pénalise à la fois l'erreur (mu) et la calibration (sigma).
    """
    return torch.mean(
        0.5 * torch.log(sigma ** 2)
        + 0.5 * ((target - mu) / sigma) ** 2
    )


def combined_loss(mu, sigma, target, alpha=0.3):
    """
    NLL + MSE pondéré.
    alpha=0.3 → 70% NLL (calibration) + 30% MSE (accuracy)
    """
    nll = gaussian_nll_loss(mu, sigma, target)
    mse = F.mse_loss(mu, target)
    return (1 - alpha) * nll + alpha * mse


# ═══════════════════════════════════════════════════════════════════════════════
# 6. TRAINING
# ═══════════════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, val_loader, epochs=100, lr=0.001,
                patience=15, save_path=None):
    """Entraîne le modèle avec early stopping."""
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5
    )
    
    best_val_loss = float('inf')
    best_state = None
    no_improve = 0
    history = {'train_loss': [], 'val_loss': [], 'val_mae': []}
    
    for epoch in range(epochs):
        # ── Train ──
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            
            mu, sigma = model(X_batch)
            loss = combined_loss(mu, sigma, y_batch)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_losses.append(loss.item())
        
        # ── Validate ──
        model.eval()
        val_losses, val_maes = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(DEVICE)
                y_batch = y_batch.to(DEVICE)
                
                mu, sigma = model(X_batch)
                loss = combined_loss(mu, sigma, y_batch)
                mae = torch.mean(torch.abs(mu - y_batch)).item()
                
                val_losses.append(loss.item())
                val_maes.append(mae)
        
        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        val_mae = np.mean(val_maes)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_mae'].append(val_mae)
        
        scheduler.step(val_loss)
        
        # ── Early stopping ──
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            marker = ' ★'
        else:
            no_improve += 1
            marker = ''
        
        if epoch % 5 == 0 or marker:
            lr_now = optimizer.param_groups[0]['lr']
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                  f"MAE: {val_mae:.1f} €/MWh | LR: {lr_now:.1e}{marker}")
        
        if no_improve >= patience:
            print(f"\n  Early stopping at epoch {epoch+1} (patience={patience})")
            break
    
    # Restore best
    if best_state:
        model.load_state_dict(best_state)
    
    return history


# ═══════════════════════════════════════════════════════════════════════════════
# 7. EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_model(model, test_loader):
    """Évalue le modèle sur le test set."""
    model.eval()
    all_mu, all_sigma, all_target = [], [], []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(DEVICE)
            mu, sigma = model(X_batch)
            all_mu.append(mu.cpu().numpy())
            all_sigma.append(sigma.cpu().numpy())
            all_target.append(y_batch.numpy())
    
    mu = np.concatenate(all_mu)
    sigma = np.concatenate(all_sigma)
    target = np.concatenate(all_target)
    
    # Metrics
    errors = mu - target
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    
    # Calibration: % de vrais prix dans l'intervalle [mu - 1.96*sigma, mu + 1.96*sigma]
    lower = mu - 1.96 * sigma
    upper = mu + 1.96 * sigma
    in_interval = ((target >= lower) & (target <= upper)).mean() * 100
    
    # Sigma moyen
    sigma_mean = sigma.mean()
    
    metrics = {
        'mae': float(mae),
        'rmse': float(rmse),
        'calibration_95': float(in_interval),
        'sigma_mean': float(sigma_mean),
    }
    
    print(f"\n  ═══ TEST RESULTS ═══")
    print(f"  MAE            : {mae:.2f} €/MWh")
    print(f"  RMSE           : {rmse:.2f} €/MWh")
    print(f"  Calibration 95%: {in_interval:.1f}% (idéal: 95%)")
    print(f"  Sigma moyen    : {sigma_mean:.2f} €/MWh")
    
    return metrics, mu, sigma, target


def plot_results(history, mu, sigma, target, save_path):
    """Plots d'entraînement et de prédiction."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('LSTM DA v3 — Training & Evaluation', fontsize=14, fontweight='bold')
    
    # Training curves
    ax = axes[0, 0]
    ax.plot(history['train_loss'], label='Train', alpha=0.8)
    ax.plot(history['val_loss'], label='Validation', alpha=0.8)
    ax.set_title('Loss'); ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_xlabel('Epoch')
    
    ax = axes[0, 1]
    ax.plot(history['val_mae'], color='orange')
    ax.set_title('Validation MAE (€/MWh)'); ax.grid(True, alpha=0.3)
    ax.set_xlabel('Epoch')
    
    # Sample predictions (5 random days)
    ax = axes[1, 0]
    n_samples = min(5, len(mu))
    indices = np.random.choice(len(mu), n_samples, replace=False)
    for idx in indices:
        x_axis = range(96)
        ax.plot(x_axis, target[idx], 'b-', alpha=0.3, linewidth=0.8)
        ax.plot(x_axis, mu[idx], 'r--', alpha=0.3, linewidth=0.8)
        ax.fill_between(x_axis,
                        mu[idx] - 1.96 * sigma[idx],
                        mu[idx] + 1.96 * sigma[idx],
                        alpha=0.05, color='red')
    ax.set_title('Sample Predictions (blue=real, red=pred)')
    ax.set_xlabel('Quarter-hour'); ax.grid(True, alpha=0.3)
    
    # Error distribution
    ax = axes[1, 1]
    all_errors = (mu - target).flatten()
    ax.hist(all_errors, bins=50, alpha=0.7, color='steelblue', edgecolor='white')
    ax.axvline(0, color='red', linewidth=2)
    ax.set_title(f'Error Distribution (mean={all_errors.mean():.1f}, std={all_errors.std():.1f})')
    ax.set_xlabel('€/MWh'); ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = save_path.replace('.pt', '_training.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Plot saved: {plot_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Train LSTM DA Price Forecaster v3')
    parser.add_argument('--prices', default='prices_with_forecasts_ML.csv',
                        help='CSV with prices + load/wind/solar forecasts')
    parser.add_argument('--physics', default='forecasting_features.csv',
                        help='CSV with velocity/acceleration/jerk')
    parser.add_argument('--output', default='../models/lstm_da_v3.pt',
                        help='Output model path')
    parser.add_argument('--seq_length', type=int, default=96,
                        help='Input sequence length (96 = 24h)')
    parser.add_argument('--hidden_size', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--patience', type=int, default=15)
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    print("=" * 70)
    print("  LSTM DA PRICE FORECASTER V3 — TRAINING")
    print(f"  Device: {DEVICE}")
    print(f"  Timestamp: {timestamp}")
    print("=" * 70)
    
    # ── 1. Load & Merge ──
    print("\n[1/6] Loading & merging data...")
    df = load_and_merge(args.prices, args.physics)
    
    # ── 2. Feature Engineering ──
    print("\n[2/6] Feature engineering...")
    df, feature_cols = engineer_features(df)
    
    # ── 3. Sequences ──
    print("\n[3/6] Creating sequences...")
    X, y, scaler, price_mean, price_std = create_sequences(
        df, feature_cols,
        seq_length=args.seq_length,
        forecast_horizon=96
    )
    
    # ── 4. Train/Val/Test split ──
    print("\n[4/6] Splitting data...")
    n = len(X)
    # Chronological split (pas de shuffle pour time series!)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    
    print(f"  Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
    
    train_loader = DataLoader(PriceDataset(X_train, y_train),
                              batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(PriceDataset(X_val, y_val),
                            batch_size=args.batch_size)
    test_loader = DataLoader(PriceDataset(X_test, y_test),
                             batch_size=args.batch_size)
    
    # ── 5. Model ──
    print("\n[5/6] Training model...")
    input_size = len(feature_cols)
    model = DALSTMv3(
        input_size=input_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        forecast_horizon=96,
        dropout=args.dropout
    ).to(DEVICE)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Architecture: LSTM({input_size}→{args.hidden_size}) × {args.num_layers} layers")
    print(f"  Parameters: {n_params:,}")
    print(f"  Output: mu(96) + sigma(96)")
    print()
    
    history = train_model(
        model, train_loader, val_loader,
        epochs=args.epochs, lr=args.lr, patience=args.patience
    )
    
    # ── 6. Evaluate & Save ──
    print("\n[6/6] Evaluating on test set...")
    metrics, mu, sigma, target = evaluate_model(model, test_loader)
    
    # Save config
    config = {
        'input_size': input_size,
        'hidden_size': args.hidden_size,
        'num_layers': args.num_layers,
        'forecast_horizon': 96,
        'dropout': args.dropout,
        'seq_length': args.seq_length,
    }
    
    # ── Save checkpoint (avec feature_cols!) ──
    save_path = args.output.replace('.pt', f'_{timestamp}.pt')
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'scaler': scaler,
        'config': config,
        'metrics': metrics,
        'feature_cols': feature_cols,  # ← IMPORTANT: sauvegardé pour réutilisation
        'price_stats': {'mean': price_mean, 'std': price_std},
        'training_info': {
            'prices_csv': args.prices,
            'physics_csv': args.physics,
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'epochs_trained': len(history['train_loss']),
            'best_val_loss': min(history['val_loss']),
        }
    }
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, save_path)
    print(f"\n  ✅ Model saved: {save_path}")
    print(f"     feature_cols: {feature_cols}")
    print(f"     config: {config}")
    print(f"     MAE: {metrics['mae']:.2f} | RMSE: {metrics['rmse']:.2f}")
    
    # Also save as "latest" for easy integration
    latest_path = args.output
    torch.save(checkpoint, latest_path)
    print(f"     Also saved as: {latest_path}")
    
    # ── Plot ──
    plot_results(history, mu, sigma, target, save_path)
    
    # ── Summary ──
    print(f"\n{'='*70}")
    print(f"  DONE — LSTM DA v3")
    print(f"  MAE: {metrics['mae']:.2f} €/MWh | RMSE: {metrics['rmse']:.2f} €/MWh")
    print(f"  Calibration 95%: {metrics['calibration_95']:.1f}%")
    print(f"  Features: {len(feature_cols)} → {feature_cols}")
    print(f"{'='*70}")
    
    # ── Intégration hint ──
    print(f"\n  Pour utiliser dans mpc_cvar_directional.py:")
    print(f"    python mpc_cvar_directional.py \\")
    print(f"      --da_model {save_path} \\")
    print(f"      --da_features prices_with_forecasts_ML.csv \\")
    print(f"      --da_data prices_with_forecasts_ML.csv \\")
    print(f"      --id_data intraday_prices.csv \\")
    print(f"      --id_model ../models/lstm_intraday_v3.pt")


if __name__ == '__main__':
    main()