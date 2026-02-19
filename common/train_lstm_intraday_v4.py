"""
=============================================================================
 train_lstm_intraday_v4.py (FIXED)
 
 LSTM Intraday v4 — Features éoliennes/solaires ENTSO-E
 
 Corrections principales:
 1. Gestion robuste des colonnes manquantes dans les données renouvelables
 2. Correction du calcul de wind_total et solar avec fallbacks
 3. Amélioration de la gestion des NaN et valeurs manquantes
 4. Meilleure validation des colonnes avant utilisation
 5. Fix du comptage des features (prix vs renouvelables)
 
 Usage:
   python train_lstm_intraday_v4_fixed.py --id_data intraday_prices.csv \
     --da_data prices_with_forecasts_ML.csv \
     --renewable_data renewable_data.csv \
     --epochs 150 --hidden 128 --layers 2
=============================================================================
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import argparse
import os

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ═══════════════════════════════════════════════════════════════════════════════
# 1. MODÈLE
# ═══════════════════════════════════════════════════════════════════════════════

class IntradayLSTMv4(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 64), nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 32), nn.GELU(),
            nn.Linear(32, 1),
        )
    
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. LOSS DIRECTIONNELLE
# ═══════════════════════════════════════════════════════════════════════════════

class DirectionalLoss(nn.Module):
    def __init__(self, w_mse=1.0, w_direction=3.0):
        super().__init__()
        self.w_mse = w_mse
        self.w_direction = w_direction
    
    def forward(self, pred, target):
        mse = (pred - target) ** 2
        sign_match = (torch.sign(pred) == torch.sign(target)).float()
        direction_weight = 1.0 + (1.0 - sign_match) * (self.w_direction - 1.0)
        weighted_mse = (mse * direction_weight).mean()
        
        significant = torch.abs(target) > 0.01
        if significant.sum() > 0:
            dir_acc = sign_match[significant].mean().item()
        else:
            dir_acc = 0.5
        
        return weighted_mse, dir_acc


# ═══════════════════════════════════════════════════════════════════════════════
# 3. DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class DeltaPriceDataset(Dataset):
    def __init__(self, features, delta_targets, lookback=16,
                 augment=False, noise_std=0.01):
        self.features = features.astype(np.float32)
        self.targets = delta_targets.astype(np.float32)
        self.lookback = lookback
        self.n = len(features) - lookback
        self.augment = augment
        self.noise_std = noise_std
    
    def __len__(self):
        return max(0, self.n)
    
    def __getitem__(self, idx):
        X = torch.FloatTensor(self.features[idx:idx + self.lookback])
        Y = torch.FloatTensor([self.targets[idx + self.lookback]])
        if self.augment:
            X = X + torch.randn_like(X) * self.noise_std
        return X, Y.squeeze()


# ═══════════════════════════════════════════════════════════════════════════════
# 4. NORMALISATION
# ═══════════════════════════════════════════════════════════════════════════════

def robust_normalize(values, p_low=None, p_high=None, low_pct=2, high_pct=98):
    if p_low is None:
        p_low = np.percentile(values, low_pct)
    if p_high is None:
        p_high = np.percentile(values, high_pct)
    clipped = np.clip(values, p_low, p_high)
    normalized = (clipped - p_low) / (p_high - p_low + 1e-6)
    return normalized.astype(np.float32), float(p_low), float(p_high)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. PRÉPARATION DES DONNÉES (FIXED)
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_data(id_csv, da_csv=None, renewable_csv=None):
    """
    Prépare les features avec données renouvelables.
    Version corrigée avec meilleure gestion des colonnes manquantes.
    """
    # ─── Prix intraday ───
    df = pd.read_csv(id_csv)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)

    if da_csv is not None and os.path.exists(da_csv):
        da_df = pd.read_csv(da_csv)
        da_df['timestamp'] = pd.to_datetime(da_df['datetime'], utc=True)
        da_df = da_df[['timestamp', 'price']].rename(columns={'price': 'price_da'})
        da_df = da_df.sort_values('timestamp').drop_duplicates(subset='timestamp')
        df = pd.merge_asof(df.sort_values('timestamp'),
                           da_df.sort_values('timestamp'),
                           on='timestamp', direction='backward')
        print(f"  DA mergé: {df['price_da'].notna().sum():,}/{len(df):,}")

    if 'price_da' not in df.columns or df['price_da'].isna().all():
        print("  ⚠️ price_da manquant, utilisation de MA comme fallback")
        df['price_da'] = df['price'].rolling(16, min_periods=1).mean()

    if 'price' not in df.columns and 'price_intraday' in df.columns:
        df['price'] = df['price_intraday']

    df = df.dropna(subset=['price']).reset_index(drop=True)

    print(f"\n  ID: {len(df):,} lignes | {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(f"  Prix: [{df['price'].min():.2f}, {df['price'].max():.2f}] €/MWh")

    # ─── Données renouvelables ───
    has_renewable = False
    renewable_features_added = []
    
    if renewable_csv is not None and os.path.exists(renewable_csv):
        print(f"\n  Loading renewable data: {renewable_csv}")
        try:
            ren_df = pd.read_csv(renewable_csv)
            ren_df['timestamp'] = pd.to_datetime(ren_df['timestamp'], utc=True)
            ren_df = ren_df.sort_values('timestamp').drop_duplicates(subset='timestamp')

            df = pd.merge_asof(df.sort_values('timestamp'),
                               ren_df.sort_values('timestamp'),
                               on='timestamp', direction='backward',
                               tolerance=pd.Timedelta('2h'))

            # Vérifier quelles colonnes sont disponibles
            ren_cols = [c for c in ren_df.columns if c != 'timestamp']
            available = [c for c in ren_cols if c in df.columns and df[c].notna().sum() > len(df) * 0.3]
            print(f"  Renewable colonnes disponibles ({len(available)}): {available[:5]}...")
            if available:
                print(f"  Coverage moyenne: {df[available].notna().mean().mean():.1%}")
                has_renewable = True
            else:
                print("  ⚠️ Aucune colonne renewable avec couverture >30%")
        except Exception as e:
            print(f"  ⚠️ Erreur lecture renewable data: {e}")
            has_renewable = False

    df = df.dropna(subset=['price', 'price_da']).reset_index(drop=True)

    stats = {}

    # ─── Target ───
    df['delta_price'] = df['price'].diff().shift(-1)
    dp = df['delta_price'].dropna()
    delta_std = dp.std()
    stats['delta_std'] = float(delta_std)
    stats['delta_mean'] = float(dp.mean())
    df['delta_price_norm'] = (df['delta_price'] / (delta_std + 1e-6)).astype(np.float32)
    print(f"\n  Δprice: std={delta_std:.2f}, P2/P98=[{dp.quantile(0.02):.1f}, {dp.quantile(0.98):.1f}]")

    # ─── FEATURES PRIX ───
    df['velocity'] = df['price'].diff().fillna(0)
    df['acceleration'] = df['velocity'].diff().fillna(0)

    df['price_norm'], stats['price_p2'], stats['price_p98'] = robust_normalize(df['price'].values)
    df['price_da_norm'], stats['da_p2'], stats['da_p98'] = robust_normalize(df['price_da'].values)
    df['velocity_norm'], stats['vel_p2'], stats['vel_p98'] = robust_normalize(df['velocity'].values)
    df['accel_norm'], stats['acc_p2'], stats['acc_p98'] = robust_normalize(df['acceleration'].values)

    df['spread_id_da'] = df['price'] - df['price_da']
    df['spread_norm'], stats['spread_p2'], stats['spread_p98'] = robust_normalize(df['spread_id_da'].values)

    for lag in [1, 2, 4, 8, 16]:
        df[f'delta_{lag}'] = df['price'].diff(lag).fillna(0)
        divisor = delta_std * max(1, lag / 4)
        df[f'delta_{lag}_norm'] = (df[f'delta_{lag}'] / (divisor + 1e-6)).astype(np.float32)

    df['direction'] = (df['velocity'] > 0).astype(np.float32)
    df['momentum'] = (np.sign(df['velocity']) == np.sign(df['acceleration'])).astype(np.float32)
    df['reversal'] = (np.sign(df['velocity']) != np.sign(df['velocity'].shift(1))).fillna(0).astype(np.float32)

    df['vol_1h'] = df['price'].rolling(4, min_periods=1).std().fillna(0)
    df['vol_4h'] = df['price'].rolling(16, min_periods=1).std().fillna(0)
    df['vol_1h_norm'] = (df['vol_1h'] / (df['vol_1h'].quantile(0.98) + 1e-6)).clip(0, 1).astype(np.float32)
    df['vol_4h_norm'] = (df['vol_4h'] / (df['vol_4h'].quantile(0.98) + 1e-6)).clip(0, 1).astype(np.float32)

    df['price_ma_4h'] = df['price'].rolling(16, min_periods=1).mean()
    df['mean_reversion'] = ((df['price'] - df['price_ma_4h']) / (delta_std + 1e-6)).clip(-3, 3).astype(np.float32)

    df['price_rank_4h'] = df['price_norm'].rolling(16, min_periods=1).rank(pct=True).fillna(0.5).astype(np.float32)
    df['price_rank_24h'] = df['price_norm'].rolling(96, min_periods=1).rank(pct=True).fillna(0.5).astype(np.float32)

    hour = df['timestamp'].dt.hour + df['timestamp'].dt.minute / 60.0
    dow = df['timestamp'].dt.dayofweek
    df['hour_sin'] = np.sin(2 * np.pi * hour / 24).astype(np.float32)
    df['hour_cos'] = np.cos(2 * np.pi * hour / 24).astype(np.float32)
    df['dow_sin'] = np.sin(2 * np.pi * dow / 7).astype(np.float32)
    df['dow_cos'] = np.cos(2 * np.pi * dow / 7).astype(np.float32)
    df['is_weekend'] = (dow >= 5).astype(np.float32)

    # Base feature list (23 features prix)
    feature_cols = [
        'price_norm', 'price_da_norm',
        'velocity_norm', 'accel_norm',
        'delta_1_norm', 'delta_2_norm', 'delta_4_norm',
        'delta_8_norm', 'delta_16_norm',
        'spread_norm', 'direction', 'momentum', 'reversal',
        'vol_1h_norm', 'vol_4h_norm', 'mean_reversion',
        'price_rank_4h', 'price_rank_24h',
        'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'is_weekend',
    ]
    n_price_features = len(feature_cols)

    # ─── FEATURES RENOUVELABLES (FIXED) ───
    if has_renewable:
        print(f"\n  Ajout des features renouvelables...")

        # Helper function pour vérifier et utiliser une colonne
        def try_add_column(col_name, threshold=0.3):
            if col_name in df.columns:
                coverage = df[col_name].notna().mean()
                if coverage > threshold:
                    return True
            return False

        # 1. Wind total actual
        wind_actual_col = None
        if try_add_column('wind_total_actual'):
            wind_actual_col = 'wind_total_actual'
        elif try_add_column('wind_onshore_actual') or try_add_column('wind_offshore_actual'):
            wind_on = df.get('wind_onshore_actual', pd.Series(0, index=df.index)).fillna(0)
            wind_off = df.get('wind_offshore_actual', pd.Series(0, index=df.index)).fillna(0)
            df['wind_total_actual'] = wind_on + wind_off
            if df['wind_total_actual'].notna().sum() > len(df) * 0.3:
                wind_actual_col = 'wind_total_actual'

        if wind_actual_col:
            df[wind_actual_col] = df[wind_actual_col].ffill().fillna(0)
            df['wind_actual_norm'], stats['wind_p2'], stats['wind_p98'] = robust_normalize(df[wind_actual_col].values)
            feature_cols.append('wind_actual_norm')
            renewable_features_added.append('wind_actual_norm')

            df['wind_ramp'] = df[wind_actual_col].diff(4).fillna(0)
            wind_ramp_std = df['wind_ramp'].std()
            if wind_ramp_std > 1e-6:
                df['wind_ramp_norm'] = (df['wind_ramp'] / wind_ramp_std).clip(-3, 3).astype(np.float32)
                stats['wind_ramp_std'] = float(wind_ramp_std)
                feature_cols.append('wind_ramp_norm')
                renewable_features_added.append('wind_ramp_norm')
            print(f"    ✓ wind_actual_norm, wind_ramp_norm")

        # 2. Solar actual
        if try_add_column('solar_actual'):
            df['solar_actual'] = df['solar_actual'].ffill().fillna(0)
            df['solar_actual_norm'], stats['solar_p2'], stats['solar_p98'] = robust_normalize(df['solar_actual'].values)
            feature_cols.append('solar_actual_norm')
            renewable_features_added.append('solar_actual_norm')

            df['solar_ramp'] = df['solar_actual'].diff(4).fillna(0)
            solar_ramp_std = df['solar_ramp'].std()
            if solar_ramp_std > 1e-6:
                df['solar_ramp_norm'] = (df['solar_ramp'] / solar_ramp_std).clip(-3, 3).astype(np.float32)
                stats['solar_ramp_std'] = float(solar_ramp_std)
                feature_cols.append('solar_ramp_norm')
                renewable_features_added.append('solar_ramp_norm')
            print(f"    ✓ solar_actual_norm, solar_ramp_norm")

        # 3. Wind forecast error
        if try_add_column('wind_forecast_error', threshold=0.2):
            df['wind_forecast_error'] = df['wind_forecast_error'].fillna(0)
            wfe_std = df['wind_forecast_error'].std()
            if wfe_std > 1e-6:
                df['wind_error_norm'] = (df['wind_forecast_error'] / wfe_std).clip(-3, 3).astype(np.float32)
                stats['wind_error_std'] = float(wfe_std)
                feature_cols.append('wind_error_norm')
                renewable_features_added.append('wind_error_norm')
                print(f"    ✓ wind_error_norm")

        # 4. Solar forecast error
        if try_add_column('solar_forecast_error', threshold=0.2):
            df['solar_forecast_error'] = df['solar_forecast_error'].fillna(0)
            sfe_std = df['solar_forecast_error'].std()
            if sfe_std > 1e-6:
                df['solar_error_norm'] = (df['solar_forecast_error'] / sfe_std).clip(-3, 3).astype(np.float32)
                stats['solar_error_std'] = float(sfe_std)
                feature_cols.append('solar_error_norm')
                renewable_features_added.append('solar_error_norm')
                print(f"    ✓ solar_error_norm")

        # 5. Renewable total
        if try_add_column('renewable_total'):
            df['renewable_total'] = df['renewable_total'].ffill().fillna(0)
            df['renewable_norm'], stats['ren_p2'], stats['ren_p98'] = robust_normalize(df['renewable_total'].values)
            feature_cols.append('renewable_norm')
            renewable_features_added.append('renewable_norm')

            df['renewable_ramp'] = df['renewable_total'].diff(4).fillna(0)
            ren_ramp_std = df['renewable_ramp'].std()
            if ren_ramp_std > 1e-6:
                df['renewable_ramp_norm'] = (df['renewable_ramp'] / ren_ramp_std).clip(-3, 3).astype(np.float32)
                stats['ren_ramp_std'] = float(ren_ramp_std)
                feature_cols.append('renewable_ramp_norm')
                renewable_features_added.append('renewable_ramp_norm')
            print(f"    ✓ renewable_norm, renewable_ramp_norm")

        if not renewable_features_added:
            print("    ⚠️ Aucune feature renouvelable n'a pu être ajoutée")

    # ─── Finaliser ───
    df = df.dropna(subset=feature_cols + ['delta_price_norm']).reset_index(drop=True)
    stats['feature_cols'] = feature_cols
    stats['n_price_features'] = n_price_features
    stats['renewable_features_added'] = renewable_features_added

    n_ren_feat = len(feature_cols) - n_price_features
    print(f"\n  Features totales: {len(feature_cols)} ({n_price_features} prix + {n_ren_feat} renouvelables)")
    if renewable_features_added:
        print(f"  Features renouvelables: {renewable_features_added}")
    print(f"  Données finales: {len(df):,} lignes")

    return df, stats


# ═══════════════════════════════════════════════════════════════════════════════
# 6. TRAINING (identique)
# ═══════════════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, val_loader, epochs, lr, device):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=8, min_lr=1e-6)
    loss_fn = DirectionalLoss(w_mse=1.0, w_direction=3.0)
    
    best_val, best_dir, best_state, patience = float('inf'), 0, None, 0
    train_losses, val_losses = [], []
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*60}")
    print(f"  ENTRAÎNEMENT — {n_params:,} params | Device: {device}")
    print(f"{'='*60}\n")
    
    for epoch in range(epochs):
        model.train()
        t_loss, t_dir, n_b = 0, 0, 0
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            pred = model(X)
            loss, dir_acc = loss_fn(pred, Y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item(); t_dir += dir_acc; n_b += 1
        t_loss /= n_b; t_dir /= n_b
        train_losses.append(t_loss)
        
        model.eval()
        v_loss, v_dir, n_v = 0, 0, 0
        with torch.no_grad():
            for X, Y in val_loader:
                X, Y = X.to(device), Y.to(device)
                loss, dir_acc = loss_fn(model(X), Y)
                v_loss += loss.item(); v_dir += dir_acc; n_v += 1
        v_loss /= n_v; v_dir /= n_v
        val_losses.append(v_loss)
        
        scheduler.step(v_loss)
        
        if v_loss < best_val:
            best_val = v_loss; best_dir = v_dir
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"Train: {t_loss:.6f} (dir={t_dir:.1%}) | "
                  f"Val: {v_loss:.6f} (dir={v_dir:.1%}) | "
                  f"LR: {optimizer.param_groups[0]['lr']:.1e}"
                  f"{' *best*' if patience == 0 else ''}")
        
        if patience >= 25:
            print(f"  ⚠️ Early stop epoch {epoch+1}")
            break
    
    model.load_state_dict(best_state)
    model.to(device)
    print(f"\n  ✓ Best Val: {best_val:.6f} | Direction: {best_dir:.1%}")
    return model, train_losses, val_losses


def evaluate(model, test_loader, device, stats):
    model.eval()
    all_pred, all_true = [], []
    with torch.no_grad():
        for X, Y in test_loader:
            all_pred.append(model(X.to(device)).cpu().numpy())
            all_true.append(Y.numpy())
    
    pred_norm = np.concatenate(all_pred)
    true_norm = np.concatenate(all_true)
    delta_std = stats['delta_std']
    pred_eur = pred_norm * delta_std
    true_eur = true_norm * delta_std
    
    mae = np.mean(np.abs(pred_eur - true_eur))
    rmse = np.sqrt(np.mean((pred_eur - true_eur)**2))
    corr = np.corrcoef(pred_eur, true_eur)[0, 1] if len(pred_eur) > 1 else 0
    
    significant = np.abs(true_eur) > 0.5
    dir_acc = np.mean(np.sign(pred_eur[significant]) == np.sign(true_eur[significant])) if significant.sum() > 0 else 0.5
    
    significant_5 = np.abs(true_eur) > 5.0
    dir_acc_5 = np.mean(np.sign(pred_eur[significant_5]) == np.sign(true_eur[significant_5])) if significant_5.sum() > 0 else 0.5
    
    dir_acc_all = np.mean(np.sign(pred_eur) == np.sign(true_eur))
    
    correct = np.sign(pred_eur) == np.sign(true_eur)
    pnl = np.where(correct, np.abs(true_eur), -np.abs(true_eur))
    avg_pnl = pnl.mean()
    sharpe = pnl.mean() / (pnl.std() + 1e-6) * np.sqrt(96 * 252)
    
    # Confiance
    conf_threshold = np.median(np.abs(pred_eur[pred_eur != 0])) if (pred_eur != 0).sum() > 0 else 1.0
    high_conf = np.abs(pred_eur) > conf_threshold
    hc_sig = high_conf & significant
    dir_acc_conf = np.mean(np.sign(pred_eur[hc_sig]) == np.sign(true_eur[hc_sig])) if hc_sig.sum() > 0 else 0.5
    
    print(f"\n{'='*60}")
    print(f"  TEST — LSTM v4 (prix + renouvelables)")
    print(f"{'='*60}")
    print(f"  MAE        : {mae:.3f} €/MWh")
    print(f"  RMSE       : {rmse:.3f} €/MWh")
    print(f"  Corr       : {corr:.4f}")
    print(f"  ────────────────────────────────────")
    print(f"  Dir (all)  : {dir_acc_all:.1%}")
    print(f"  Dir (>0.5€): {dir_acc:.1%}  ← IMPORTANT")
    print(f"  Dir (>5€)  : {dir_acc_5:.1%}  ← GROS MOUVEMENTS")
    print(f"  Dir (conf) : {dir_acc_conf:.1%}")
    print(f"  ────────────────────────────────────")
    print(f"  PnL moyen  : {avg_pnl:+.3f} €/pas")
    print(f"  Sharpe     : {sharpe:.2f}")
    
    return {
        'mae': mae, 'rmse': rmse, 'corr': corr,
        'direction_acc': dir_acc, 'direction_acc_all': dir_acc_all,
        'direction_acc_5': dir_acc_5,
        'direction_acc_confident': dir_acc_conf,
        'avg_pnl': avg_pnl, 'sharpe': sharpe,
        'pred_eur': pred_eur, 'true_eur': true_eur,
    }


def plot_results(metrics, train_losses, val_losses, save_path='lstm_intraday_v4_results.png'):
    pred = metrics['pred_eur']
    true = metrics['true_eur']
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f'LSTM v4 (prix + renouvelables) — '
                 f'Dir: {metrics["direction_acc"]:.0%} | '
                 f'Dir>5€: {metrics["direction_acc_5"]:.0%} | '
                 f'MAE: {metrics["mae"]:.1f}€ | '
                 f'PnL: {metrics["avg_pnl"]:+.2f}€/pas',
                 fontsize=13, fontweight='bold')
    
    ax = axes[0, 0]
    ax.plot(train_losses, label='Train', color='#2962ff', linewidth=2)
    ax.plot(val_losses, label='Val', color='#ff6d00', linewidth=2)
    ax.set_title('Loss'); ax.legend(); ax.grid(True, alpha=0.3)
    
    ax = axes[0, 1]
    idx = np.random.choice(len(pred), min(5000, len(pred)), replace=False)
    ax.scatter(true[idx], pred[idx], alpha=0.1, s=5, c='#42a5f5')
    lim = np.percentile(np.abs(np.concatenate([true, pred])), 99)
    ax.plot([-lim, lim], [-lim, lim], 'r--', lw=1.5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_title(f'Scatter (R={metrics["corr"]:.3f})'); ax.grid(True, alpha=0.3)
    
    ax = axes[0, 2]
    up_correct = ((pred > 0) & (true > 0)).sum()
    up_wrong = ((pred > 0) & (true <= 0)).sum()
    down_correct = ((pred < 0) & (true < 0)).sum()
    down_wrong = ((pred < 0) & (true >= 0)).sum()
    matrix = [[down_correct, down_wrong], [up_wrong, up_correct]]
    ax.imshow(matrix, cmap='Blues')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['Réel ↓', 'Réel ↑'])
    ax.set_yticks([0, 1]); ax.set_yticklabels(['Prédit ↓', 'Prédit ↑'])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{matrix[i][j]:,}', ha='center', va='center', fontsize=12, fontweight='bold')
    ax.set_title('Confusion direction')
    
    ax = axes[1, 0]
    errors = pred - true
    p5, p95 = np.percentile(errors, [5, 95])
    ax.hist(errors[(errors > p5) & (errors < p95)], bins=50, color='#ef5350', alpha=0.7)
    ax.axvline(0, color='black', linewidth=2)
    ax.set_title('Distribution erreurs'); ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    n_show = min(96 * 3, len(pred))
    ax.plot(true[:n_show], 'b-', linewidth=1, alpha=0.7, label='Réel')
    ax.plot(pred[:n_show], 'r-', linewidth=1, alpha=0.5, label='Prédit')
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.set_title('3 jours'); ax.legend(); ax.grid(True, alpha=0.3)
    
    ax = axes[1, 2]
    correct = np.sign(pred) == np.sign(true)
    pnl = np.where(correct, np.abs(true), -np.abs(true))
    ax.plot(np.cumsum(pnl), color='#26a69a', linewidth=2)
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.set_title(f'PnL cumulé (Sharpe={metrics["sharpe"]:.1f})'); ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [PLOT] {save_path}")


def main():
    parser = argparse.ArgumentParser(description='LSTM Intraday v4 (Fixed)')
    parser.add_argument('--id_data', required=True)
    parser.add_argument('--da_data', default=None)
    parser.add_argument('--renewable_data', default=None,
                        help='CSV with wind/solar data from ENTSO-E')
    parser.add_argument('--lookback', type=int, default=16)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()
    
    print("=" * 60)
    print("  LSTM Intraday v4 (FIXED) — Prix + Renouvelables ENTSO-E")
    print("=" * 60)
    
    # 1. Data
    print("\n[1/5] Chargement...")
    df, stats = prepare_data(args.id_data, args.da_data, args.renewable_data)
    feature_cols = stats['feature_cols']
    
    # 2. Split
    print(f"\n[2/5] Split...")
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    
    df_train = df.iloc[:train_end].reset_index(drop=True)
    df_val = df.iloc[train_end:val_end].reset_index(drop=True)
    df_test = df.iloc[val_end:].reset_index(drop=True)
    print(f"  Train: {len(df_train):,} | Val: {len(df_val):,} | Test: {len(df_test):,}")
    
    # 3. Datasets
    print(f"\n[3/5] Datasets...")
    train_ds = DeltaPriceDataset(df_train[feature_cols].values,
                                  df_train['delta_price_norm'].values,
                                  lookback=args.lookback, augment=True)
    val_ds = DeltaPriceDataset(df_val[feature_cols].values,
                                df_val['delta_price_norm'].values,
                                lookback=args.lookback)
    test_ds = DeltaPriceDataset(df_test[feature_cols].values,
                                 df_test['delta_price_norm'].values,
                                 lookback=args.lookback)
    print(f"  Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")
    
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_ld = DataLoader(val_ds, batch_size=args.batch_size)
    test_ld = DataLoader(test_ds, batch_size=args.batch_size)
    
    # 4. Train
    print(f"\n[4/5] Modèle ({len(feature_cols)} features)...")
    model = IntradayLSTMv4(
        input_size=len(feature_cols),
        hidden_size=args.hidden,
        num_layers=args.layers,
        dropout=args.dropout,
    ).to(DEVICE)
    
    model, tl, vl = train_model(model, train_ld, val_ld, args.epochs, args.lr, DEVICE)
    
    # 5. Eval
    print(f"\n[5/5] Évaluation...")
    metrics = evaluate(model, test_ld, DEVICE, stats)
    plot_results(metrics, tl, vl)
    
    # Save
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models')
    os.makedirs(model_dir, exist_ok=True)
    save_path = args.output or os.path.join(model_dir, 'lstm_intraday_v4.pt')
    
    n_price_feat = stats.get('n_price_features', 23)
    n_ren_feat = len(feature_cols) - n_price_feat
    
    torch.save({
        'model_state_dict': model.cpu().state_dict(),
        'config': {
            'input_size': len(feature_cols),
            'hidden_size': args.hidden,
            'num_layers': args.layers,
            'dropout': args.dropout,
            'lookback': args.lookback,
            'feature_cols': feature_cols,
            'n_price_features': n_price_feat,
            'n_renewable_features': n_ren_feat,
        },
        'stats': stats,
        'metrics': {k: float(v) for k, v in metrics.items()
                    if isinstance(v, (int, float, np.floating))},
    }, save_path)
    
    print(f"\n{'='*60}")
    print(f"  ✅ {save_path}")
    print(f"  Features: {len(feature_cols)} ({n_price_feat} prix + {n_ren_feat} renouvelables)")
    if stats.get('renewable_features_added'):
        print(f"  Renewable: {', '.join(stats['renewable_features_added'])}")
    print(f"  Direction: {metrics['direction_acc']:.0%} | Dir>5€: {metrics['direction_acc_5']:.0%}")
    print(f"  MAE: {metrics['mae']:.1f}€ | PnL: {metrics['avg_pnl']:+.2f}€/pas")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()