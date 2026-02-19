"""
=============================================================================
 mpc_intraday_v2.py
 
 MPC Intraday v2 — Trade UNIQUEMENT pendant les heures vides du DA
 
 Logique:
   1. DA schedule fixé (contrat)
   2. Heures actives DA → ON TOUCHE PAS
   3. Heures "rien" DA (schedule ≈ 0) → MPC trade en intraday
   4. Budget cycles: 5/jour total, DA prend ~0.8, reste ~4.2 pour ID
   5. Pas de pénalité d'imbalance (on ne dévie pas du DA)
 
 Usage:
   python mpc_intraday_v2.py --da_data prices_with_forecasts_ML.csv \
                             --id_data intraday_dynamics.csv \
                             --id_model ..\models\lstm_intraday_v2.pt \
                             --days 30 --max_cycles_total 5.0
=============================================================================
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import casadi as ca
import matplotlib.pyplot as plt
import argparse
import os

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTES BATTERIE
# ─────────────────────────────────────────────────────────────────────────────
BATTERY_CAPACITY = 900
MAX_POWER = 900
EFFICIENCY = 0.94
SOC_MIN = 0.20
SOC_MAX = 0.80
SOC_INIT = 0.50
DT = 0.25  # 15 min
USABLE_CAPACITY = BATTERY_CAPACITY * (SOC_MAX - SOC_MIN)  # 540 kWh


# ═══════════════════════════════════════════════════════════════════════════════
# 1. LSTM INTRADAY v2 (Δprice)
# ═══════════════════════════════════════════════════════════════════════════════

class IntradayLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=48, num_layers=1, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 24), nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(24, 1))
    
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class IntradayForecaster:
    def __init__(self, model_path, device='cpu'):
        self.device = torch.device(device)
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        self.config = ckpt['config']
        self.stats = ckpt['stats']
        
        self.model = IntradayLSTM(
            input_size=self.config['input_size'],
            hidden_size=self.config['hidden_size'],
            num_layers=self.config['num_layers'],
            dropout=self.config.get('dropout', 0.3),
        ).to(self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()
        
        self.lookback = self.config['lookback']
        self.feature_cols = self.config['feature_cols']
        self.delta_std = self.stats.get('delta_std', 6.0)
        
        print(f"  [LSTM-ID v2] {self.config['input_size']} features, "
              f"lookback={self.lookback}, delta_std={self.delta_std:.2f}")
    
    def predict_delta(self, feature_window):
        """Prédit Δprice en €/MWh."""
        X = torch.FloatTensor(feature_window).unsqueeze(0).to(self.device)
        with torch.no_grad():
            delta_norm = self.model(X).cpu().item()
        return delta_norm * self.delta_std
    
    def predict_price(self, feature_window, last_price):
        """Prédit le prochain prix = last_price + Δprice."""
        delta = self.predict_delta(feature_window)
        return last_price + delta, delta


# ═══════════════════════════════════════════════════════════════════════════════
# 2. MPC INTRADAY (trade seulement pendant les heures vides)
# ═══════════════════════════════════════════════════════════════════════════════

class IntradayMPC:
    """
    MPC qui trade en intraday UNIQUEMENT pendant les heures 
    où le DA ne fait rien.
    
    Logique simple à chaque pas "vide":
      - LSTM prédit Δprice
      - Si Δprice > seuil → prix va monter → ACHETER maintenant (charge)
      - Si Δprice < -seuil → prix va baisser → VENDRE maintenant (décharge)
      - Si |Δprice| < seuil → pas assez de signal → rien
    
    Aussi: mini-arbitrage sur les heures vides consécutives
      - Cherche les creux et pics dans les prix ID prédits
      - Charge aux creux, décharge aux pics
    """
    
    def __init__(self, horizon=4, min_spread=5.0):
        """
        horizon: pas à l'avance pour l'optimisation
        min_spread: spread minimum en €/MWh pour trader (couvre le round-trip loss)
        """
        self.horizon = horizon
        self.min_spread = min_spread
        self.capacity = BATTERY_CAPACITY
        self.max_power = MAX_POWER
        self.eta_ch = np.sqrt(EFFICIENCY)
        self.eta_dis = np.sqrt(EFFICIENCY)
        self.solver_opts = {
            'ipopt.print_level': 0,
            'print_time': False,
            'ipopt.max_iter': 200,
            'ipopt.tol': 1e-5,
        }
    
    def optimize_window(self, price_forecasts, soc_current, cycle_budget_kwh):
        """
        Optimise sur une fenêtre de H pas (tous en heures vides).
        
        Args:
            price_forecasts: prix ID prédits pour les H prochains pas
            soc_current: SOC actuel
            cycle_budget_kwh: énergie restante pour le budget cycles (kWh)
        
        Returns:
            power: puissance pour le premier pas (kW, >0 = décharge, <0 = charge)
        """
        H = min(self.horizon, len(price_forecasts))
        if H == 0:
            return 0.0
        
        prices = np.array(price_forecasts[:H], dtype=float)
        
        # Vérifier s'il y a assez de spread pour trader
        if prices.max() - prices.min() < self.min_spread:
            return 0.0
        
        opti = ca.Opti()
        
        P_ch = opti.variable(H)
        P_dis = opti.variable(H)
        soc = opti.variable(H + 1)
        
        # Objectif: maximiser profit intraday
        revenue = 0
        for t in range(H):
            revenue += prices[t] * (P_dis[t] - P_ch[t]) * DT / 1000.0
        opti.minimize(-revenue)
        
        # Contraintes SOC
        opti.subject_to(soc[0] == soc_current)
        for t in range(H):
            delta = (P_ch[t] * self.eta_ch - P_dis[t] / self.eta_dis) * DT / self.capacity
            opti.subject_to(soc[t+1] == soc[t] + delta)
            opti.subject_to(P_ch[t] >= 0)
            opti.subject_to(P_ch[t] <= self.max_power)
            opti.subject_to(P_dis[t] >= 0)
            opti.subject_to(P_dis[t] <= self.max_power)
            opti.subject_to(soc[t+1] >= SOC_MIN)
            opti.subject_to(soc[t+1] <= SOC_MAX)
        
        # Contrainte budget cycles
        total_throughput = 0
        for t in range(H):
            total_throughput += (P_ch[t] + P_dis[t]) * DT
        opti.subject_to(total_throughput <= cycle_budget_kwh)
        opti.subject_to(soc[H] == soc_current)
        opti.solver('ipopt', self.solver_opts)
        
        try:
            sol = opti.solve()
            P_ch_val = float(sol.value(P_ch[0]))
            P_dis_val = float(sol.value(P_dis[0]))
            return P_dis_val - P_ch_val  # >0 décharge, <0 charge
        except:
            return 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# 3. BESS ENVIRONMENT
# ═══════════════════════════════════════════════════════════════════════════════

class BESSEnv:
    def __init__(self):
        self.soc = SOC_INIT
        self.capacity = BATTERY_CAPACITY
        self.max_power = MAX_POWER
        self.eta = EFFICIENCY
    
    def reset(self, soc_init=SOC_INIT):
        self.soc = soc_init
    
    def step(self, power_kw, price):
        """power_kw: >0 charge, <0 décharge (convention env)"""
        power = np.clip(power_kw, -self.max_power, self.max_power)
        eta_ch = np.sqrt(self.eta)
        eta_dis = np.sqrt(self.eta)
        
        if power > 0:
            delta = power * eta_ch * DT / self.capacity
        else:
            delta = power / eta_dis * DT / self.capacity
        
        new_soc = np.clip(self.soc + delta, SOC_MIN, SOC_MAX)
        actual_delta = new_soc - self.soc
        
        if actual_delta > 0:
            actual_power = actual_delta * self.capacity / (eta_ch * DT)
        elif actual_delta < 0:
            actual_power = actual_delta * self.capacity * eta_dis / DT
        else:
            actual_power = 0.0
        
        revenue = -actual_power * price * DT / 1000.0
        self.soc = new_soc
        return {'soc': self.soc, 'reward': revenue, 'power_kw': actual_power}


# ═══════════════════════════════════════════════════════════════════════════════
# 4. DA OPTIMIZER
# ═══════════════════════════════════════════════════════════════════════════════

class DayAheadOptimizer:
    def __init__(self):
        self.capacity = BATTERY_CAPACITY
        self.max_power = MAX_POWER
        self.eta_ch = np.sqrt(EFFICIENCY)
        self.eta_dis = np.sqrt(EFFICIENCY)
        self.solver_opts = {
            'ipopt.print_level': 0, 'print_time': False,
            'ipopt.max_iter': 1000, 'ipopt.tol': 1e-6,
        }
    
    def optimize(self, prices, soc_init=SOC_INIT, max_cycles=1.5):
        N = len(prices)
        prices = np.array(prices, dtype=float)
        opti = ca.Opti()
        
        P_ch = opti.variable(N)
        P_dis = opti.variable(N)
        soc = opti.variable(N + 1)
        
        revenue = 0
        for t in range(N):
            revenue += prices[t] * (P_dis[t] - P_ch[t]) * DT / 1000.0
        opti.minimize(-revenue)
        
        if max_cycles is not None:
            max_throughput = max_cycles * 2 * USABLE_CAPACITY
            total_throughput = 0
            for t in range(N):
                total_throughput += (P_ch[t] + P_dis[t]) * DT
            opti.subject_to(total_throughput <= max_throughput)
        
        opti.subject_to(soc[0] == soc_init)
        for t in range(N):
            delta = (P_ch[t] * self.eta_ch - P_dis[t] / self.eta_dis) * DT / self.capacity
            opti.subject_to(soc[t+1] == soc[t] + delta)
            opti.subject_to(P_ch[t] >= 0)
            opti.subject_to(P_ch[t] <= self.max_power)
            opti.subject_to(P_dis[t] >= 0)
            opti.subject_to(P_dis[t] <= self.max_power)
            opti.subject_to(soc[t+1] >= SOC_MIN)
            opti.subject_to(soc[t+1] <= SOC_MAX)
        
        opti.solver('ipopt', self.solver_opts)
        
        try:
            sol = opti.solve()
            P_ch_val = np.array(sol.value(P_ch)).flatten()
            P_dis_val = np.array(sol.value(P_dis)).flatten()
            power = P_dis_val - P_ch_val
            soc_val = np.array(sol.value(soc)).flatten()
            
            # Calculer cycles DA
            throughput = np.sum((P_ch_val + P_dis_val) * DT)
            cycles_da = throughput / (2 * USABLE_CAPACITY)
            
            rev = float(np.sum(power * prices * DT / 1000.0))
            return {
                'power': power, 'soc': soc_val, 'revenue': rev,
                'cycles': cycles_da, 'status': 'Optimal',
            }
        except:
            return {
                'power': np.zeros(N), 'soc': np.ones(N+1)*soc_init,
                'revenue': 0.0, 'cycles': 0.0, 'status': 'Failed',
            }


# ═══════════════════════════════════════════════════════════════════════════════
# 5. PRÉPARATION FEATURES INTRADAY
# ═══════════════════════════════════════════════════════════════════════════════

def robust_normalize(values, low_pct=2, high_pct=98):
    p_low = np.percentile(values, low_pct)
    p_high = np.percentile(values, high_pct)
    clipped = np.clip(values, p_low, p_high)
    return ((clipped - p_low) / (p_high - p_low + 1e-6)).astype(np.float32), p_low, p_high


def prepare_id_features(df):
    """Prépare les features intraday (même logique que train_lstm_intraday_v2)."""
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    df = df.dropna(subset=['price', 'price_da', 'velocity', 'acceleration']).reset_index(drop=True)
    
    # Delta price
    delta_std = df['price'].diff().std()
    
    # Normalisation
    df['price_norm'], _, _ = robust_normalize(df['price'].values)
    df['price_da_norm'], _, _ = robust_normalize(df['price_da'].values)
    df['velocity_norm'], _, _ = robust_normalize(df['velocity'].values)
    df['accel_norm'], _, _ = robust_normalize(df['acceleration'].values)
    
    # Spread
    df['spread_id_da'] = df['price'] - df['price_da']
    df['spread_norm'], _, _ = robust_normalize(df['spread_id_da'].values)
    
    # Deltas
    df['delta_1'] = df['price'].diff().fillna(0)
    df['delta_2'] = df['price'].diff(2).fillna(0)
    df['delta_4'] = df['price'].diff(4).fillna(0)
    df['delta_1_norm'] = (df['delta_1'] / (delta_std + 1e-6)).astype(np.float32)
    df['delta_2_norm'] = (df['delta_2'] / (delta_std + 1e-6)).astype(np.float32)
    df['delta_4_norm'] = (df['delta_4'] / (delta_std + 1e-6)).astype(np.float32)
    
    # Signaux
    df['direction'] = (df['velocity'] > 0).astype(np.float32)
    df['momentum'] = (np.sign(df['velocity']) == np.sign(df['acceleration'])).astype(np.float32)
    df['reversal'] = (np.sign(df['velocity']) != np.sign(df['velocity'].shift(1))).fillna(0).astype(np.float32)
    
    # Volatilité
    df['vol_1h'] = df['price'].rolling(4, min_periods=1).std().fillna(0)
    df['vol_1h_norm'] = (df['vol_1h'] / (df['vol_1h'].quantile(0.98) + 1e-6)).clip(0, 1).astype(np.float32)
    
    # Rang
    df['price_rank_4h'] = (df['price_norm'].rolling(16, min_periods=1)
                           .rank(pct=True).astype(np.float32).fillna(0.5))
    
    # Temporel
    hour = df['timestamp'].dt.hour + df['timestamp'].dt.minute / 60.0
    dow = df['timestamp'].dt.dayofweek
    df['hour_sin'] = np.sin(2 * np.pi * hour / 24).astype(np.float32)
    df['hour_cos'] = np.cos(2 * np.pi * hour / 24).astype(np.float32)
    df['dow_sin'] = np.sin(2 * np.pi * dow / 7).astype(np.float32)
    df['dow_cos'] = np.cos(2 * np.pi * dow / 7).astype(np.float32)
    df['is_weekend'] = (dow >= 5).astype(np.float32)
    
    df['date'] = df['timestamp'].dt.date
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 6. SIMULATION JOURNÉE
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_day(da_schedule, da_prices, id_prices, id_features_df,
                 id_forecaster, mpc, max_cycles_total, da_cycles,
                 verbose=False):
    """
    Simule une journée: DA fixé + MPC trade les heures vides.
    """
    assert len(da_schedule) == 96
    
    lookback = id_forecaster.lookback
    feature_cols = id_forecaster.feature_cols
    
    # Identifier les heures vides (DA schedule ≈ 0)
    IDLE_THRESHOLD = 10.0  # kW — en dessous, c'est considéré "rien"
    is_idle = np.abs(da_schedule) < IDLE_THRESHOLD
    n_idle = is_idle.sum()
    
    # Budget cycles pour l'intraday
    cycles_id_budget = max_cycles_total - da_cycles
    cycle_budget_kwh = cycles_id_budget * 2 * USABLE_CAPACITY  # énergie totale dispo
    
    # Simuler
    env = BESSEnv()
    env.reset(SOC_INIT)
    
    # D'abord exécuter le DA pour avoir le SOC à chaque pas
    # (on a besoin du SOC post-DA pour savoir d'où part l'intraday)
    env_da = BESSEnv()
    env_da.reset(SOC_INIT)
    soc_after_da = np.zeros(97)
    soc_after_da[0] = SOC_INIT
    da_profit = 0.0
    
    for t in range(96):
        step = env_da.step(-da_schedule[t], id_prices[t])
        soc_after_da[t+1] = env_da.soc
        da_profit += step['reward']
    
    # Maintenant simuler DA + ID
    env.reset(SOC_INIT)
    total_profit = 0.0
    id_profit = 0.0
    id_throughput = 0.0
    history = []
    
    for t in range(96):
        if is_idle[t]:
            # ─── HEURE VIDE: MPC trade en intraday ───
            id_power = 0.0
            
            # Vérifier budget cycles restant
            remaining_budget = cycle_budget_kwh - id_throughput
            
            if remaining_budget > 0 and t >= lookback and t < len(id_features_df):
                feat_start = t - lookback
                feat_end = t
                
                if feat_end <= len(id_features_df) and feat_end - feat_start == lookback:
                    features_window = id_features_df[feature_cols].values[feat_start:feat_end]
                    last_price = id_prices[max(0, t-1)]
                    predicted_price, predicted_delta = id_forecaster.predict_price(
                        features_window, last_price)
                    
                    # Construire prévisions pour les prochains pas vides
                    future_prices = []
                    current_price = predicted_price
                    for h in range(mpc.horizon):
                        future_t = t + h
                        if future_t < 96 and is_idle[future_t]:
                            future_prices.append(current_price)
                            # Décroissance vers la moyenne pour les pas suivants
                            current_price = current_price * 0.9 + id_prices[t] * 0.1
                        else:
                            break
                    
                    if len(future_prices) >= 1:
                        id_power = mpc.optimize_window(
                            price_forecasts=future_prices,
                            soc_current=env.soc,
                            cycle_budget_kwh=remaining_budget,
                        )
            
            # Exécuter: DA (rien) + ID power
            step = env.step(-id_power, id_prices[t])
            id_throughput += abs(step['power_kw']) * DT
            id_profit += step['reward']
            total_profit += step['reward']
            
            history.append({
                'timestep': t, 'hour': t * 0.25,
                'price_id': id_prices[t], 'price_da': da_prices[t],
                'da_schedule': da_schedule[t],
                'id_power': id_power, 'actual_power': step['power_kw'],
                'soc': env.soc, 'reward': step['reward'],
                'mode': 'INTRADAY',
            })
        else:
            # ─── HEURE DA: exécuter le schedule DA, pas de MPC ───
            step = env.step(-da_schedule[t], id_prices[t])
            total_profit += step['reward']
            
            history.append({
                'timestep': t, 'hour': t * 0.25,
                'price_id': id_prices[t], 'price_da': da_prices[t],
                'da_schedule': da_schedule[t],
                'id_power': 0, 'actual_power': step['power_kw'],
                'soc': env.soc, 'reward': step['reward'],
                'mode': 'DA',
            })
    
    id_cycles = id_throughput / (2 * USABLE_CAPACITY)
    total_cycles = da_cycles + id_cycles
    
    return {
        'da_profit': da_profit,
        'total_profit': total_profit,
        'id_profit': id_profit,
        'da_cycles': da_cycles,
        'id_cycles': id_cycles,
        'total_cycles': total_cycles,
        'n_idle_hours': n_idle,
        'history': history,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 7. MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='DA + Intraday MPC v2')
    parser.add_argument('--da_data', type=str, required=True)
    parser.add_argument('--id_data', type=str, required=True)
    parser.add_argument('--id_model', type=str, required=True)
    parser.add_argument('--days', type=int, default=30)
    parser.add_argument('--max_cycles_total', type=float, default=5.0,
                        help='Max cycles/jour total (DA + ID)')
    parser.add_argument('--da_max_cycles', type=float, default=1.5,
                        help='Max cycles pour le DA')
    parser.add_argument('--mpc_horizon', type=int, default=4)
    parser.add_argument('--min_spread', type=float, default=5.0,
                        help='Spread minimum en €/MWh pour trader ID')
    args = parser.parse_args()
    
    print("=" * 65)
    print("  DA + INTRADAY MPC v2")
    print("  DA fixé → MPC trade les heures vides uniquement")
    print(f"  Cycles: {args.max_cycles_total}/jour total "
          f"(DA≤{args.da_max_cycles}, ID≤{args.max_cycles_total - args.da_max_cycles})")
    print("=" * 65)
    
    # 1. Données DA
    print(f"\n[1/5] Données DA...")
    da_df = pd.read_csv(args.da_data)
    da_df['datetime'] = pd.to_datetime(da_df['datetime'])
    da_df['date'] = da_df['datetime'].dt.date
    print(f"  {len(da_df):,} lignes DA")
    
    # 2. Données ID
    print(f"\n[2/5] Données Intraday...")
    id_df_raw = pd.read_csv(args.id_data)
    id_df = prepare_id_features(id_df_raw)
    print(f"  {len(id_df):,} lignes ID préparées")
    
    # 3. LSTM
    print(f"\n[3/5] LSTM Intraday...")
    id_forecaster = IntradayForecaster(args.id_model)
    
    # 4. Setup
    print(f"\n[4/5] Setup...")
    da_optimizer = DayAheadOptimizer()
    mpc = IntradayMPC(horizon=args.mpc_horizon, min_spread=args.min_spread)
    
    # Jours communs
    da_days = set(da_df.groupby('date').filter(lambda g: len(g) == 96)['date'].unique())
    id_days = set(id_df.groupby('date').filter(lambda g: len(g) >= 96)['date'].unique())
    common_days = sorted(da_days & id_days)
    eval_days = common_days[-args.days:]
    
    print(f"  Jours communs: {len(common_days)} | Évaluation: {len(eval_days)}")
    
    # 5. Simulation
    print(f"\n[5/5] Simulation...")
    print(f"  {'Date':>12} | {'DA':>8} | {'DA+ID':>8} | {'ID gain':>8} | "
          f"{'Cyc DA':>6} | {'Cyc ID':>6} | {'Idle':>4}")
    print(f"  {'-'*72}")
    
    results = []
    
    for i, day in enumerate(eval_days):
        # Prix DA
        day_da = da_df[da_df['date'] == day].sort_values('datetime')
        if len(day_da) != 96:
            continue
        da_prices = day_da['price'].values
        
        # Prix et features ID
        day_id = id_df[id_df['date'] == day].sort_values('timestamp')
        if len(day_id) < 96:
            continue
        day_id = day_id.iloc[:96].reset_index(drop=True)
        id_prices = day_id['price'].values
        
        # DA optimizer
        da_result = da_optimizer.optimize(
            da_prices, soc_init=SOC_INIT, max_cycles=args.da_max_cycles)
        da_schedule = da_result['power']
        da_cycles = da_result['cycles']
        
        # Simuler DA + MPC intraday
        day_result = simulate_day(
            da_schedule=da_schedule,
            da_prices=da_prices,
            id_prices=id_prices,
            id_features_df=day_id,
            id_forecaster=id_forecaster,
            mpc=mpc,
            max_cycles_total=args.max_cycles_total,
            da_cycles=da_cycles,
        )
        day_result['date'] = str(day)
        results.append(day_result)
        
        if (i + 1) % 5 == 1 or i < 3:
            print(f"  {day} | {day_result['da_profit']:+8.1f} | "
                  f"{day_result['total_profit']:+8.1f} | "
                  f"{day_result['id_profit']:+8.1f} | "
                  f"{day_result['da_cycles']:6.2f} | "
                  f"{day_result['id_cycles']:6.2f} | "
                  f"{day_result['n_idle_hours']:4d}")
    
    if not results:
        print("  Aucun résultat!")
        return
    
    # ─── Résumé ───
    da_profits = [r['da_profit'] for r in results]
    total_profits = [r['total_profit'] for r in results]
    id_profits = [r['id_profit'] for r in results]
    da_cyc = [r['da_cycles'] for r in results]
    id_cyc = [r['id_cycles'] for r in results]
    
    print(f"\n{'='*65}")
    print(f"  RÉSULTATS DA + INTRADAY MPC v2")
    print(f"{'='*65}")
    print(f"  Jours             : {len(results)}")
    print(f"  ─── PROFIT ───")
    print(f"  DA seul           : {np.mean(da_profits):+.2f} €/jour "
          f"(total: {np.sum(da_profits):+.0f}€)")
    print(f"  DA + Intraday     : {np.mean(total_profits):+.2f} €/jour "
          f"(total: {np.sum(total_profits):+.0f}€)")
    print(f"  Gain Intraday     : {np.mean(id_profits):+.2f} €/jour "
          f"(total: {np.sum(id_profits):+.0f}€)")
    print(f"  Gain ID %         : {np.mean(id_profits)/np.mean(da_profits)*100:+.1f}%")
    print(f"  Jours ID positifs : {sum(1 for p in id_profits if p > 0)}/{len(results)}")
    print(f"  ─── CYCLES ───")
    print(f"  DA cycles/jour    : {np.mean(da_cyc):.2f}")
    print(f"  ID cycles/jour    : {np.mean(id_cyc):.2f}")
    print(f"  Total cycles/jour : {np.mean([r['total_cycles'] for r in results]):.2f} "
          f"(max: {args.max_cycles_total})")
    print(f"  ─── HEURES VIDES ───")
    print(f"  Moy heures vides  : {np.mean([r['n_idle_hours'] for r in results]):.0f}/96 pas")
    
    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f'DA + Intraday MPC v2 — '
                 f'DA: {np.mean(da_profits):+.1f}€ + '
                 f'ID: {np.mean(id_profits):+.1f}€ = '
                 f'{np.mean(total_profits):+.1f}€/jour',
                 fontsize=13, fontweight='bold')
    
    x = np.arange(len(results))
    
    ax = axes[0, 0]
    ax.bar(x, da_profits, label='DA', color='#2962ff', alpha=0.7)
    ax.bar(x, id_profits, bottom=da_profits, label='Intraday',
           color='#26a69a', alpha=0.7)
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.set_ylabel('Profit (€)'); ax.set_title('Profit par jour (DA + ID)')
    ax.legend(); ax.grid(True, alpha=0.3)
    
    ax = axes[0, 1]
    colors = ['green' if p > 0 else 'red' for p in id_profits]
    ax.bar(x, id_profits, color=colors, alpha=0.7)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_ylabel('Gain ID (€)'); ax.set_title('Profit Intraday seul')
    ax.grid(True, alpha=0.3)
    
    ax = axes[0, 2]
    ax.plot(np.cumsum(da_profits), 'b-', lw=2, label=f'DA ({np.sum(da_profits):+.0f}€)')
    ax.plot(np.cumsum(total_profits), 'g-', lw=2,
            label=f'DA+ID ({np.sum(total_profits):+.0f}€)')
    ax.set_ylabel('Cumulé (€)'); ax.set_title('Profit Cumulé')
    ax.legend(); ax.grid(True, alpha=0.3)
    
    ax = axes[1, 0]
    ax.bar(x, da_cyc, label='DA', color='#2962ff', alpha=0.7)
    ax.bar(x, id_cyc, bottom=da_cyc, label='ID', color='#ff6d00', alpha=0.7)
    ax.axhline(args.max_cycles_total, color='red', linestyle='--', lw=2,
               label=f'Max ({args.max_cycles_total})')
    ax.set_ylabel('Cycles'); ax.set_title('Cycles/jour')
    ax.legend(); ax.grid(True, alpha=0.3)
    
    ax = axes[1, 1]
    ax.scatter(id_cyc, id_profits, c='#42a5f5', alpha=0.6, s=40)
    ax.set_xlabel('Cycles ID'); ax.set_ylabel('Profit ID (€)')
    ax.set_title('Cycles → Profit ID'); ax.grid(True, alpha=0.3)
    
    # Détail meilleur jour
    if results:
        best_idx = max(range(len(results)), key=lambda i: results[i]['id_profit'])
        r = results[best_idx]
        hist = pd.DataFrame(r['history'])
        ax = axes[1, 2]
        hours = hist['timestep'] * 0.25
        
        id_mask = hist['mode'] == 'INTRADAY'
        da_mask = hist['mode'] == 'DA'
        
        ax.plot(hours, hist['price_id'], 'b-', lw=1.5, alpha=0.7, label='Prix ID')
        ax.fill_between(hours, hist['price_id'].min(), hist['price_id'].max(),
                         where=id_mask, alpha=0.1, color='green',
                         label='Heures ID')
        ax.set_xlabel('Heures'); ax.set_ylabel('Prix (€/MWh)')
        ax.set_title(f'Meilleur jour: {r["date"]} (+{r["id_profit"]:.1f}€ ID)')
        ax.legend(); ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('da_mpc_intraday_v2_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [PLOT] da_mpc_intraday_v2_results.png")
    
    print(f"\n{'='*65}")
    print(f"  ✅ PIPELINE DA + INTRADAY v2 COMPLET")
    print(f"{'='*65}")


if __name__ == '__main__':
    main()