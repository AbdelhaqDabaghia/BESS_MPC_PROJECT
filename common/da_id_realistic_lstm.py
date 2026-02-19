"""
=============================================================================
 da_id_direction_v3.py
 
 DA + Intraday avec LSTM v3 — Stratégie DIRECTIONNELLE
 
 Le LSTM v3 a 76% direction accuracy (80% sur gros mouvements).
 Au lieu de passer les prédictions dans un optimiseur LP (qui a besoin
 de prix absolus précis), on utilise directement la DIRECTION prédite:
 
   - LSTM prédit Δprice > 0 (hausse) → CHARGE (acheter avant la hausse)
   - LSTM prédit Δprice < 0 (baisse) → DÉCHARGE (vendre avant la baisse)
   - |Δprice| < seuil → NE RIEN FAIRE (faible conviction)
 
 Avantages:
   - Exploite directement les 76% de direction accuracy
   - Pas de dépendance aux niveaux de prix prédits
   - Contrôle du risque via seuil de confiance
   - Chaque trade est indépendant (pas d'erreur composée)
=============================================================================
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import argparse
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import timedelta

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ═══════════════════════════════════════════════════════════════════════════════
# 1. MODÈLE LSTM (chargement compatible v2/v3)
# ═══════════════════════════════════════════════════════════════════════════════

class IntradayLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=48, num_layers=1, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        if hidden_size >= 64:
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size, 48), nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(48, 16), nn.GELU(),
                nn.Linear(16, 1))
        else:
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size, 24), nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(24, 1))
    
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class LSTMForecaster:
    def __init__(self, model_path, device=DEVICE):
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        self.config = checkpoint['config']
        self.stats = checkpoint['stats']
        self.delta_std = self.stats['delta_std']
        self.lookback = self.config['lookback']
        self.feature_cols = self.config['feature_cols']
        
        self.model = IntradayLSTM(
            input_size=self.config['input_size'],
            hidden_size=self.config['hidden_size'],
            num_layers=self.config['num_layers'],
            dropout=0.0  # Pas de dropout en inférence
        ).to(device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        self.device = device
        
        metrics = checkpoint.get('metrics', {})
        print(f"  [LSTM] {len(self.feature_cols)} features, lookback={self.lookback}")
        print(f"  [LSTM] delta_std={self.delta_std:.2f} €/MWh")
        print(f"  [LSTM] Train direction: {metrics.get('direction_acc', 0):.1%}")
    
    def predict_delta(self, features_sequence):
        """Prédit Δprice normalisé depuis une séquence de features [lookback, n_features]."""
        with torch.no_grad():
            x = torch.FloatTensor(features_sequence).unsqueeze(0).to(self.device)
            pred_norm = self.model(x).item()
        return pred_norm, pred_norm * self.delta_std  # (normalisé, €/MWh)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. NORMALISATION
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
# 3. PRÉPARATION DES FEATURES
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_id_features(id_df, da_df=None):
    df = id_df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    if 'price' not in df.columns and 'price_intraday' in df.columns:
        df['price'] = df['price_intraday']
    
    df['velocity'] = df['price'].diff().fillna(0)
    df['acceleration'] = df['velocity'].diff().fillna(0)
    
    if da_df is not None and 'price_da' not in df.columns:
        da_tmp = da_df[['datetime', 'price']].copy()
        da_tmp.columns = ['timestamp', 'price_da']
        da_tmp['timestamp'] = pd.to_datetime(da_tmp['timestamp'])
        df = pd.merge_asof(df.sort_values('timestamp'),
                           da_tmp.sort_values('timestamp'),
                           on='timestamp', direction='backward')
    
    if 'price_da' not in df.columns:
        df['price_da'] = df['price'].rolling(16, min_periods=1).mean()
    
    df = df.dropna(subset=['price', 'price_da']).reset_index(drop=True)
    
    delta_std = df['price'].diff().std()
    if delta_std == 0 or np.isnan(delta_std):
        delta_std = 6.0
    
    df['price_norm'], _, _ = robust_normalize(df['price'].values)
    df['price_da_norm'], _, _ = robust_normalize(df['price_da'].values)
    df['velocity_norm'], _, _ = robust_normalize(df['velocity'].values)
    df['accel_norm'], _, _ = robust_normalize(df['acceleration'].values)
    
    df['spread_id_da'] = df['price'] - df['price_da']
    df['spread_norm'], _, _ = robust_normalize(df['spread_id_da'].values)
    
    df['delta_1'] = df['price'].diff().fillna(0)
    df['delta_2'] = df['price'].diff(2).fillna(0)
    df['delta_4'] = df['price'].diff(4).fillna(0)
    df['delta_8'] = df['price'].diff(8).fillna(0)
    df['delta_16'] = df['price'].diff(16).fillna(0)
    df['delta_1_norm'] = (df['delta_1'] / (delta_std + 1e-6)).astype(np.float32)
    df['delta_2_norm'] = (df['delta_2'] / (delta_std + 1e-6)).astype(np.float32)
    df['delta_4_norm'] = (df['delta_4'] / (delta_std + 1e-6)).astype(np.float32)
    df['delta_8_norm'] = (df['delta_8'] / (delta_std * 2 + 1e-6)).astype(np.float32)
    df['delta_16_norm'] = (df['delta_16'] / (delta_std * 3 + 1e-6)).astype(np.float32)
    
    df['direction'] = (df['velocity'] > 0).astype(np.float32)
    df['momentum'] = (np.sign(df['velocity']) == np.sign(df['acceleration'])).astype(np.float32)
    df['reversal'] = (np.sign(df['velocity']) != np.sign(df['velocity'].shift(1))).fillna(0).astype(np.float32)
    
    df['vol_1h'] = df['price'].rolling(4, min_periods=1).std().fillna(0)
    df['vol_4h'] = df['price'].rolling(16, min_periods=1).std().fillna(0)
    df['vol_1h_norm'] = (df['vol_1h'] / (df['vol_1h'].quantile(0.98) + 1e-6)).clip(0, 1).astype(np.float32)
    df['vol_4h_norm'] = (df['vol_4h'] / (df['vol_4h'].quantile(0.98) + 1e-6)).clip(0, 1).astype(np.float32)
    
    df['price_ma_4h'] = df['price'].rolling(16, min_periods=1).mean()
    df['mean_reversion'] = ((df['price'] - df['price_ma_4h']) / (delta_std + 1e-6)).clip(-3, 3).astype(np.float32)
    
    df['price_rank_4h'] = (df['price_norm'].rolling(16, min_periods=1)
                           .rank(pct=True).astype(np.float32).fillna(0.5))
    df['price_rank_24h'] = (df['price_norm'].rolling(96, min_periods=1)
                            .rank(pct=True).astype(np.float32).fillna(0.5))
    
    hour = df['timestamp'].dt.hour + df['timestamp'].dt.minute / 60.0
    dow = df['timestamp'].dt.dayofweek
    df['hour_sin'] = np.sin(2 * np.pi * hour / 24).astype(np.float32)
    df['hour_cos'] = np.cos(2 * np.pi * hour / 24).astype(np.float32)
    df['dow_sin'] = np.sin(2 * np.pi * dow / 7).astype(np.float32)
    df['dow_cos'] = np.cos(2 * np.pi * dow / 7).astype(np.float32)
    df['is_weekend'] = (dow >= 5).astype(np.float32)
    
    df['date'] = df['timestamp'].dt.date
    return df, delta_std


# ═══════════════════════════════════════════════════════════════════════════════
# 4. BESS PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════════

BESS_CAPACITY = 1.0   # MWh
BESS_POWER = 0.25     # MW (15min → 0.0625 MWh par pas)
BESS_EFF = 0.90       # Round-trip efficiency
SOC_MIN = 0.1
SOC_MAX = 0.9
ENERGY_PER_STEP = BESS_POWER * 0.25  # 0.0625 MWh par pas de 15min


# ═══════════════════════════════════════════════════════════════════════════════
# 5. STRATÉGIE DA (optimizer classique)
# ═══════════════════════════════════════════════════════════════════════════════

def solve_da_schedule(prices_96, max_cycles=1.5):
    """
    Optimisation DA simple: charge aux prix les plus bas, décharge aux plus hauts.
    Retourne schedule (96,) avec -1=charge, +1=décharge, 0=idle
    et le SOC résultant.
    """
    n = len(prices_96)
    schedule = np.zeros(n)
    soc = np.zeros(n + 1)
    soc[0] = 0.5  # SOC initial 50%
    
    # Identifier les meilleurs créneaux charge/décharge
    max_energy = max_cycles * BESS_CAPACITY  # Total energy throughput
    steps_charge = int(max_energy / ENERGY_PER_STEP)
    
    # Classer les pas par prix
    sorted_idx = np.argsort(prices_96)
    charge_slots = set(sorted_idx[:steps_charge])
    discharge_slots = set(sorted_idx[-steps_charge:])
    
    # Simuler
    for t in range(n):
        if t in charge_slots and soc[t] + ENERGY_PER_STEP / BESS_CAPACITY <= SOC_MAX:
            schedule[t] = -1  # Charge
            soc[t + 1] = soc[t] + ENERGY_PER_STEP / BESS_CAPACITY
        elif t in discharge_slots and soc[t] - ENERGY_PER_STEP / BESS_CAPACITY >= SOC_MIN:
            schedule[t] = +1  # Décharge
            soc[t + 1] = soc[t] - ENERGY_PER_STEP / BESS_CAPACITY
        else:
            soc[t + 1] = soc[t]
    
    return schedule, soc


def compute_da_profit(schedule, prices_96):
    """Calcule le profit DA."""
    profit = 0.0
    for t in range(len(schedule)):
        if schedule[t] == +1:  # Décharge = vente
            profit += ENERGY_PER_STEP * prices_96[t] * np.sqrt(BESS_EFF)
        elif schedule[t] == -1:  # Charge = achat
            profit -= ENERGY_PER_STEP * prices_96[t] / np.sqrt(BESS_EFF)
    return profit


# ═══════════════════════════════════════════════════════════════════════════════
# 6. STRATÉGIE ID — DIRECTIONNELLE (LE CŒUR DE L'INNOVATION)
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_id_directional(forecaster, id_features_df, feature_cols,
                            day_id_prices, day_id_indices,
                            da_schedule, initial_soc,
                            confidence_threshold=0.3,
                            max_id_cycles=3.5):
    """
    Stratégie intraday directionnelle.
    
    Pour chaque pas libre (pas de position DA), le LSTM prédit la direction:
    - Δ > +seuil → on CHARGE (le prix va monter, on achète avant)
    - Δ < -seuil → on DÉCHARGE (le prix va baisser, on vend avant)
    - |Δ| < seuil → on ne fait RIEN
    
    IMPORTANT: "le prix va monter" → on veut ACHETER (charger) maintenant
    car on pourra revendre plus cher après. Et vice-versa.
    
    Wait — c'est l'inverse. Si le prix va MONTER dans le futur:
    - On devrait avoir DÉJÀ acheté avant
    - Ou on peut VENDRE maintenant car le prix actuel sera bientôt plus bas
    
    En fait, la logique est:
    - Δ > 0 (prix va monter) → le prix ACTUEL est relativement bas → CHARGE
    - Δ < 0 (prix va baisser) → le prix ACTUEL est relativement haut → DÉCHARGE
    
    Non, reconsidérons. Δprice = price(t+1) - price(t).
    Si Δ > 0, le prix au pas SUIVANT sera plus haut qu'actuellement.
    → Le prix actuel est un bon moment pour ACHETER (charger)
    → Car on revendra plus tard quand c'est plus cher
    
    Mais on ne fait que 1 pas à la fois, donc:
    Si Δ > 0 et on charge maintenant, on paie le prix actuel.
    Si Δ < 0 et on décharge maintenant, on vend au prix actuel (qui est haut vs t+1).
    
    La vraie question: est-ce que le prix actuel est dans un creux ou un pic?
    
    Approche SIMPLIFIÉE et CORRECTE:
    - On regarde le Δ prédit pour le PROCHAIN pas
    - Si prix va monter (Δ>0): charge maintenant → l'énergie stockée aura plus de valeur
    - Si prix va baisser (Δ<0): décharge maintenant → on vend au prix actuel (plus haut)
    """
    
    lookback = forecaster.lookback
    n_steps = len(day_id_prices)
    
    # Track SOC et trades
    soc = initial_soc
    id_profit = 0.0
    id_energy_traded = 0.0
    max_id_energy = max_id_cycles * BESS_CAPACITY
    
    n_trades = 0
    n_correct = 0
    n_predictions = 0
    
    trades = []  # Pour debug
    
    for i in range(n_steps):
        # Pas de position DA active? 
        # Si DA charge ou décharge à ce pas, on exécute le DA, pas l'ID
        da_step = i  # Mapping direct (96 pas DA = 96 pas ID pour une journée)
        if da_step < len(da_schedule) and da_schedule[da_step] != 0:
            # Exécuter le DA schedule
            if da_schedule[da_step] == -1:  # DA charge
                new_soc = soc + ENERGY_PER_STEP / BESS_CAPACITY
                if new_soc <= SOC_MAX:
                    soc = new_soc
            elif da_schedule[da_step] == +1:  # DA décharge
                new_soc = soc - ENERGY_PER_STEP / BESS_CAPACITY
                if new_soc >= SOC_MIN:
                    soc = new_soc
            continue
        
        # Pas libre → prédiction LSTM
        global_idx = day_id_indices[i]
        if global_idx < lookback:
            continue
        
        feat_start = global_idx - lookback
        feat_end = global_idx
        
        if feat_end > len(id_features_df):
            continue
        
        try:
            features = id_features_df[feature_cols].values[feat_start:feat_end]
            if features.shape[0] != lookback:
                continue
            
            pred_norm, pred_eur = forecaster.predict_delta(features)
            n_predictions += 1
            
            # Vérifier le vrai Δ pour tracking (si pas le dernier pas)
            real_delta = None
            if i + 1 < n_steps:
                real_delta = day_id_prices[i + 1] - day_id_prices[i]
            
            # Limiter l'énergie totale tradée
            if id_energy_traded >= max_id_energy:
                continue
            
            # === DÉCISION DIRECTIONNELLE ===
            action = 0  # 0=idle, -1=charge, +1=décharge
            
            if pred_eur > confidence_threshold:
                # Prix va monter → charge maintenant (acheter bas)
                if soc + ENERGY_PER_STEP / BESS_CAPACITY <= SOC_MAX:
                    action = -1  # Charge
            elif pred_eur < -confidence_threshold:
                # Prix va baisser → décharge maintenant (vendre haut)
                if soc - ENERGY_PER_STEP / BESS_CAPACITY >= SOC_MIN:
                    action = +1  # Décharge
            
            # Exécuter
            if action == -1:
                cost = ENERGY_PER_STEP * day_id_prices[i] / np.sqrt(BESS_EFF)
                id_profit -= cost
                soc += ENERGY_PER_STEP / BESS_CAPACITY
                id_energy_traded += ENERGY_PER_STEP
                n_trades += 1
                if real_delta is not None and real_delta > 0:
                    n_correct += 1
                trades.append(('charge', day_id_prices[i], pred_eur, real_delta))
                
            elif action == +1:
                revenue = ENERGY_PER_STEP * day_id_prices[i] * np.sqrt(BESS_EFF)
                id_profit += revenue
                soc -= ENERGY_PER_STEP / BESS_CAPACITY
                id_energy_traded += ENERGY_PER_STEP
                n_trades += 1
                if real_delta is not None and real_delta < 0:
                    n_correct += 1
                trades.append(('discharge', day_id_prices[i], pred_eur, real_delta))
                
        except Exception as e:
            continue
    
    direction_acc = n_correct / max(n_trades, 1)
    
    return {
        'profit': id_profit,
        'soc_final': soc,
        'n_trades': n_trades,
        'n_predictions': n_predictions,
        'direction_acc': direction_acc,
        'energy_traded': id_energy_traded,
        'trades': trades,
    }


def simulate_id_oracle(day_id_prices, da_schedule, initial_soc, max_id_cycles=3.5):
    """Oracle parfait: connaît les vrais prix futurs."""
    n_steps = len(day_id_prices)
    soc = initial_soc
    id_profit = 0.0
    id_energy = 0.0
    max_energy = max_id_cycles * BESS_CAPACITY
    
    for i in range(n_steps):
        da_step = i
        if da_step < len(da_schedule) and da_schedule[da_step] != 0:
            if da_schedule[da_step] == -1:
                new_soc = soc + ENERGY_PER_STEP / BESS_CAPACITY
                if new_soc <= SOC_MAX:
                    soc = new_soc
            elif da_schedule[da_step] == +1:
                new_soc = soc - ENERGY_PER_STEP / BESS_CAPACITY
                if new_soc >= SOC_MIN:
                    soc = new_soc
            continue
        
        if id_energy >= max_energy:
            continue
        
        # Oracle: regarde le vrai Δ futur
        if i + 1 < n_steps:
            real_delta = day_id_prices[i + 1] - day_id_prices[i]
        else:
            continue
        
        if real_delta > 0.5:  # Prix va monter → charge
            if soc + ENERGY_PER_STEP / BESS_CAPACITY <= SOC_MAX:
                id_profit -= ENERGY_PER_STEP * day_id_prices[i] / np.sqrt(BESS_EFF)
                soc += ENERGY_PER_STEP / BESS_CAPACITY
                id_energy += ENERGY_PER_STEP
        elif real_delta < -0.5:  # Prix va baisser → décharge
            if soc - ENERGY_PER_STEP / BESS_CAPACITY >= SOC_MIN:
                id_profit += ENERGY_PER_STEP * day_id_prices[i] * np.sqrt(BESS_EFF)
                soc -= ENERGY_PER_STEP / BESS_CAPACITY
                id_energy += ENERGY_PER_STEP
    
    return id_profit


# ═══════════════════════════════════════════════════════════════════════════════
# 7. SIMULATION COMPLÈTE
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='DA+ID Directionnel v3')
    parser.add_argument('--da_data', required=True)
    parser.add_argument('--id_data', required=True)
    parser.add_argument('--id_model', required=True)
    parser.add_argument('--days', type=int, default=60)
    parser.add_argument('--confidence', type=float, default=2.0,
                        help='Seuil en €/MWh pour trader (défaut: 2.0)')
    parser.add_argument('--max_da_cycles', type=float, default=1.5)
    parser.add_argument('--max_id_cycles', type=float, default=3.5)
    args = parser.parse_args()
    
    print("=" * 70)
    print("  DA + INTRADAY — STRATÉGIE DIRECTIONNELLE (LSTM v3)")
    print("  LSTM prédit direction → charge/décharge directe")
    print(f"  Seuil confiance: {args.confidence} €/MWh")
    print("=" * 70)
    
    # 1. Charger DA
    print("\n[1/5] Données DA...")
    da_df = pd.read_csv(args.da_data)
    da_df['datetime'] = pd.to_datetime(da_df['datetime'])
    da_df['date'] = da_df['datetime'].dt.date
    print(f"  DA: {len(da_df):,} lignes")
    
    # 2. Charger ID
    print("\n[2/5] Données ID...")
    id_df = pd.read_csv(args.id_data)
    id_df['timestamp'] = pd.to_datetime(id_df['timestamp'])
    if 'price' not in id_df.columns and 'price_intraday' in id_df.columns:
        id_df['price'] = id_df['price_intraday']
    print(f"  ID: {len(id_df):,} lignes")
    
    # 3. Features
    print("\n[3/5] Préparation features...")
    id_features_df, delta_std = prepare_id_features(id_df, da_df)
    print(f"  Features: {len(id_features_df):,} lignes, delta_std={delta_std:.2f}")
    
    # 4. LSTM
    print("\n[4/5] Chargement LSTM...")
    forecaster = LSTMForecaster(args.id_model, DEVICE)
    feature_cols = forecaster.feature_cols
    
    missing = [c for c in feature_cols if c not in id_features_df.columns]
    if missing:
        print(f"  ⚠️ Features manquantes: {missing}")
        return
    print(f"  ✓ Toutes les {len(feature_cols)} features présentes")
    
    # 5. Simulation
    print("\n[5/5] Simulation...")
    
    # Trouver les jours communs
    da_dates = set(da_df['date'].unique())
    id_dates = set(id_features_df['date'].unique())
    common_dates = sorted(da_dates & id_dates)
    print(f"  Jours communs: {len(common_dates)}")
    
    # Prendre les N derniers jours
    eval_dates = common_dates[-args.days:]
    print(f"  Évaluation: {len(eval_dates)} jours ({eval_dates[0]} → {eval_dates[-1]})")
    
    # Résultats
    results = []
    all_dir_acc = []
    
    print(f"\n  {'Date':>12} | {'DA€':>8} | {'ID_LSTM€':>9} | {'ID_Orac€':>9} | "
          f"{'Dir%':>5} | {'Trades':>6} | {'LSTM/Orac':>10}")
    print(f"  {'-'*75}")
    
    for day_i, date in enumerate(eval_dates):
        # --- DA ---
        day_da = da_df[da_df['date'] == date].sort_values('datetime')
        if len(day_da) < 20:
            continue
        
        # Padding à 96 pas
        da_prices = day_da['price'].values
        if len(da_prices) < 96:
            da_prices = np.pad(da_prices, (0, 96 - len(da_prices)),
                               mode='edge')
        da_prices = da_prices[:96]
        
        da_schedule, da_soc = solve_da_schedule(da_prices, args.max_da_cycles)
        da_profit = compute_da_profit(da_schedule, da_prices)
        
        # --- ID ---
        day_id = id_features_df[id_features_df['date'] == date].sort_values('timestamp')
        if len(day_id) < 20:
            continue
        
        day_id_prices = day_id['price'].values
        day_id_indices = day_id.index.values
        
        # Réduire da_schedule à la taille réelle du jour ID
        n_id = len(day_id_prices)
        da_schedule_id = da_schedule[:n_id] if n_id <= 96 else np.pad(
            da_schedule, (0, n_id - 96), mode='constant')
        
        # LSTM directionnel
        lstm_result = simulate_id_directional(
            forecaster, id_features_df, feature_cols,
            day_id_prices, day_id_indices,
            da_schedule_id, initial_soc=0.5,
            confidence_threshold=args.confidence,
            max_id_cycles=args.max_id_cycles)
        
        # Oracle directionnel
        oracle_profit = simulate_id_oracle(
            day_id_prices, da_schedule_id, initial_soc=0.5,
            max_id_cycles=args.max_id_cycles)
        
        lstm_profit = lstm_result['profit']
        dir_acc = lstm_result['direction_acc']
        n_trades = lstm_result['n_trades']
        
        results.append({
            'date': date,
            'da_profit': da_profit,
            'lstm_profit': lstm_profit,
            'oracle_profit': oracle_profit,
            'direction_acc': dir_acc,
            'n_trades': n_trades,
        })
        
        if n_trades > 0:
            all_dir_acc.append(dir_acc)
        
        # Print every 7 days
        if day_i % 7 == 0 and len(results) > 0:
            ratio = lstm_profit / (oracle_profit + 1e-6) * 100 if oracle_profit != 0 else 0
            print(f"  {str(date):>12} | {da_profit:>+8.1f} | {lstm_profit:>+9.1f} | "
                  f"{oracle_profit:>+9.1f} | {dir_acc:>4.0%} | {n_trades:>6} | "
                  f"{ratio:>+9.1f}%")
    
    # ═══════════════════════════════════════════════════════════════════════
    # RÉSULTATS
    # ═══════════════════════════════════════════════════════════════════════
    
    if not results:
        print("  Aucun résultat!")
        return
    
    res_df = pd.DataFrame(results)
    n_days = len(res_df)
    
    da_avg = res_df['da_profit'].mean()
    lstm_avg = res_df['lstm_profit'].mean()
    oracle_avg = res_df['oracle_profit'].mean()
    lstm_positive = (res_df['lstm_profit'] > 0).sum()
    oracle_positive = (res_df['oracle_profit'] > 0).sum()
    avg_dir = np.mean(all_dir_acc) if all_dir_acc else 0
    avg_trades = res_df['n_trades'].mean()
    
    total_lstm = da_avg + lstm_avg
    total_oracle = da_avg + oracle_avg
    
    capture = lstm_avg / oracle_avg * 100 if oracle_avg != 0 else 0
    
    print(f"\n{'='*70}")
    print(f"  RÉSULTATS — STRATÉGIE DIRECTIONNELLE")
    print(f"{'='*70}")
    print(f"  Jours                  : {n_days}")
    print(f"  Seuil confiance        : {args.confidence} €/MWh")
    print(f"  ─── DA ───")
    print(f"  DA profit              : {da_avg:+.2f} €/jour ({da_avg*365:+,.0f} €/an)")
    print(f"  ─── INTRADAY ───")
    print(f"  Oracle (direction pft) : {oracle_avg:+.2f} €/jour ({oracle_positive}/{n_days} jours >0)")
    print(f"  LSTM directionnel      : {lstm_avg:+.2f} €/jour ({lstm_positive}/{n_days} jours >0)")
    print(f"  Capture LSTM/Oracle    : {capture:+.1f}%")
    print(f"  Direction accuracy     : {avg_dir:.1%}")
    print(f"  Trades/jour moyen      : {avg_trades:.1f}")
    print(f"  ─── TOTAL ───")
    print(f"  DA + Oracle            : {total_oracle:+.2f} €/jour ({total_oracle*365:+,.0f} €/an)")
    print(f"  DA + LSTM              : {total_lstm:+.2f} €/jour ({total_lstm*365:+,.0f} €/an)")
    print(f"  ─── ANALYSE ───")
    
    # Stats par confiance
    if all_dir_acc:
        high_conf_days = [r for r in results if r['direction_acc'] > 0.55]
        if high_conf_days:
            hc_avg = np.mean([r['lstm_profit'] for r in high_conf_days])
            print(f"  Jours dir>55%          : {len(high_conf_days)} → PnL moyen: {hc_avg:+.2f} €")
    
    print(f"{'='*70}")
    
    # === SWEEP du seuil de confiance ===
    print(f"\n  === ANALYSE SEUIL DE CONFIANCE ===")
    print(f"  {'Seuil':>8} | {'LSTM€/j':>9} | {'Dir%':>5} | {'Trades/j':>9} | {'Jours>0':>8}")
    print(f"  {'-'*50}")
    
    # Sauvegarder pour le plot
    thresholds_results = []
    
    for threshold in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0]:
        t_results = []
        for date in eval_dates:
            day_id = id_features_df[id_features_df['date'] == date].sort_values('timestamp')
            if len(day_id) < 20:
                continue
            day_da = da_df[da_df['date'] == date].sort_values('datetime')
            if len(day_da) < 20:
                continue
            
            da_prices = day_da['price'].values
            if len(da_prices) < 96:
                da_prices = np.pad(da_prices, (0, 96 - len(da_prices)), mode='edge')
            da_prices = da_prices[:96]
            da_schedule, _ = solve_da_schedule(da_prices, args.max_da_cycles)
            
            day_id_prices = day_id['price'].values
            day_id_indices = day_id.index.values
            n_id = len(day_id_prices)
            da_schedule_id = da_schedule[:n_id] if n_id <= 96 else np.pad(
                da_schedule, (0, n_id - 96), mode='constant')
            
            r = simulate_id_directional(
                forecaster, id_features_df, feature_cols,
                day_id_prices, day_id_indices,
                da_schedule_id, initial_soc=0.5,
                confidence_threshold=threshold,
                max_id_cycles=args.max_id_cycles)
            t_results.append(r)
        
        if t_results:
            avg_pnl = np.mean([r['profit'] for r in t_results])
            avg_dir = np.mean([r['direction_acc'] for r in t_results if r['n_trades'] > 0]) \
                      if any(r['n_trades'] > 0 for r in t_results) else 0
            avg_tr = np.mean([r['n_trades'] for r in t_results])
            pos = sum(1 for r in t_results if r['profit'] > 0)
            print(f"  {threshold:>7.1f}€ | {avg_pnl:>+9.2f} | {avg_dir:>4.0%} | "
                  f"{avg_tr:>8.1f} | {pos:>3}/{len(t_results)}")
            thresholds_results.append({
                'threshold': threshold, 'pnl': avg_pnl, 'dir': avg_dir,
                'trades': avg_tr, 'positive_days': pos
            })
    
    # === PLOT ===
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'DA+ID Directionnel (LSTM v3) — Seuil={args.confidence}€\n'
                 f'LSTM: {lstm_avg:+.1f}€/j | Oracle: {oracle_avg:+.1f}€/j | '
                 f'Dir: {np.mean(all_dir_acc) if all_dir_acc else 0:.0%}',
                 fontsize=14, fontweight='bold')
    
    # PnL journalier
    ax = axes[0, 0]
    dates_plot = range(n_days)
    ax.bar(dates_plot, res_df['lstm_profit'], alpha=0.7, label='LSTM', color='steelblue')
    ax.bar(dates_plot, res_df['oracle_profit'], alpha=0.3, label='Oracle', color='green')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axhline(lstm_avg, color='steelblue', linewidth=2, linestyle='--', label=f'LSTM moy={lstm_avg:+.1f}€')
    ax.set_xlabel('Jour'); ax.set_ylabel('PnL ID (€)')
    ax.set_title('PnL Intraday / jour'); ax.legend(); ax.grid(True, alpha=0.3)
    
    # PnL cumulé
    ax = axes[0, 1]
    ax.plot(np.cumsum(res_df['da_profit']), 'b-', linewidth=2, label='DA')
    ax.plot(np.cumsum(res_df['lstm_profit']), 'r-', linewidth=2, label='ID LSTM')
    ax.plot(np.cumsum(res_df['oracle_profit']), 'g--', linewidth=1, alpha=0.5, label='ID Oracle')
    ax.plot(np.cumsum(res_df['da_profit'] + res_df['lstm_profit']),
            'purple', linewidth=2, label='DA+LSTM')
    ax.set_xlabel('Jour'); ax.set_ylabel('PnL cumulé (€)')
    ax.set_title('PnL cumulé'); ax.legend(); ax.grid(True, alpha=0.3)
    
    # Direction accuracy
    if all_dir_acc:
        ax = axes[1, 0]
        ax.hist(all_dir_acc, bins=20, color='#42a5f5', alpha=0.7, edgecolor='white')
        ax.axvline(0.5, color='red', linewidth=2, linestyle='--', label='Hasard (50%)')
        ax.axvline(np.mean(all_dir_acc), color='green', linewidth=2,
                   label=f'Moyenne ({np.mean(all_dir_acc):.0%})')
        ax.set_xlabel('Direction accuracy'); ax.set_title('Distribution dir. accuracy / jour')
        ax.legend(); ax.grid(True, alpha=0.3)
    
    # Seuil sweep
    if thresholds_results:
        ax = axes[1, 1]
        thresholds = [r['threshold'] for r in thresholds_results]
        pnls = [r['pnl'] for r in thresholds_results]
        ax.plot(thresholds, pnls, 'bo-', linewidth=2, markersize=8)
        ax.axhline(0, color='red', linewidth=1, linestyle='--')
        ax.set_xlabel('Seuil confiance (€/MWh)'); ax.set_ylabel('PnL moyen (€/jour)')
        ax.set_title('PnL vs Seuil de confiance'); ax.grid(True, alpha=0.3)
        
        # Annoter le meilleur
        best_idx = np.argmax(pnls)
        ax.annotate(f'Optimal: {thresholds[best_idx]}€ → {pnls[best_idx]:+.1f}€/j',
                    xy=(thresholds[best_idx], pnls[best_idx]),
                    xytext=(thresholds[best_idx] + 1, pnls[best_idx] + 2),
                    arrowprops=dict(arrowstyle='->', color='red'),
                    fontsize=11, fontweight='bold', color='red')
    
    plt.tight_layout()
    plt.savefig('da_id_direction_v3.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [PLOT] da_id_direction_v3.png")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()