"""
=============================================================================
 mpc_cvar_directional.py — v2 HALF-CYCLE + CasADi

 Architecture:
   Soir J-1:
     1. LSTM DA Student-t → 96 prix prédits
     2. CasADi optimizer(prix, soc_carry) → puissance continue optimale
     3. Convertir → schedule discret (-1, 0, +1) + bid_prices
   Jour J:
     4. Clearing: bids vs prix réels → schedule accepté
     5. MPC intraday demi-cycles:
        - Pré-charge pour décharges DA futures (au meilleur prix ID)
        - Pré-décharge pour charges DA futures (au meilleur prix ID)
        - Mean-reversion opportuniste si spread ID-DA > seuil
     6. soc_carry = SOC final réel → jour suivant

 Batterie: 900 kWh / 900 kW / SOC 20-80% / η=95%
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

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ═══════════════════════════════════════════════════════════════════════════════
# BATTERIE — SOURCE DE VÉRITÉ UNIQUE
# ═══════════════════════════════════════════════════════════════════════════════

CAPACITY_KWH = 900
MAX_POWER_KW = 900
SOC_MIN = 0.20
SOC_MAX = 0.80
SOC_INIT = 0.50
EFF_CHARGE = 0.95
EFF_DISCHARGE = 0.95
DT = 0.25  # 15 min

CAPACITY_MWH = CAPACITY_KWH / 1000           
POWER_MW = MAX_POWER_KW / 1000               
STEP_MWH = POWER_MW * DT                     
SOC_STEP = STEP_MWH / CAPACITY_MWH           
SOC_USABLE = SOC_MAX - SOC_MIN              
SOC_SAFETY_MARGIN = 0.02

# Coût d'efficacité par demi-cycle (un seul trajet, pas round-trip)
HALF_CYCLE_LOSS = 1.0 - EFF_CHARGE  # 5% perdu à la charge
# Coût round-trip pour comparaison
ROUND_TRIP_EFF = EFF_CHARGE * EFF_DISCHARGE   # 0.9025


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 1 — CasADi DA Optimizer (remplace create_da_plan)
# ═══════════════════════════════════════════════════════════════════════════════

def create_da_plan_casadi(da_prices_predicted, soc_init, max_cycles=2):
    """
    Optimise le plan DA via CasADi.
    Retourne un schedule discret + bid_prices.
    
    Fallback sur l'optimizer simple si CasADi n'est pas disponible.
    """
    try:
        import casadi as ca
        return _casadi_optimize(da_prices_predicted, soc_init, max_cycles)
    except ImportError:
        print("  ⚠️ CasADi non disponible, fallback optimizer simple")
        return _simple_optimize(da_prices_predicted, soc_init, max_cycles)


def _casadi_optimize(da_prices_predicted, soc_init, max_cycles):
    """Optimisation CasADi complète."""
    import casadi as ca
    
    N = min(len(da_prices_predicted), 96)
    prices = np.array(da_prices_predicted[:N], dtype=float)
    if N < 96:
        prices = np.pad(prices, (0, 96 - N), mode='edge')
        N = 96
    
    opti = ca.Opti()
    
    # Variables: puissance continue [kW] (>0 = décharge, <0 = charge)
    P = opti.variable(N)
    soc = opti.variable(N + 1)
    
    # Objectif: maximiser le revenu
    revenue = ca.sum1(P * prices) * DT / 1000  # €
    opti.minimize(-revenue)
    
    # Contraintes
    opti.subject_to(soc[0] == soc_init)
    
    for t in range(N):
        # Dynamique SOC: P>0 = décharge (SOC baisse), P<0 = charge (SOC monte)
        # Charge: énergie stockée = |P| × dt × η_charge / capacity
        # Décharge: énergie retirée = |P| × dt / (η_discharge × capacity)
        # Simplifié avec η moyen pour rester linéaire:
        opti.subject_to(soc[t+1] == soc[t] - P[t] * DT / (CAPACITY_KWH * EFF_CHARGE))
        
        # Limites de puissance
        opti.subject_to(P[t] >= -MAX_POWER_KW)
        opti.subject_to(P[t] <= MAX_POWER_KW)
    
    # Limites SOC
    opti.subject_to(soc >= SOC_MIN)
    opti.subject_to(soc <= SOC_MAX)
    
    # SOC terminal = SOC initial (cycle complet)
    opti.subject_to(soc[N] == soc_init)
    
    # Limite de cycles (énergie chargée totale)
    charged_energy = ca.sum1(ca.fmax(-P, 0)) * DT  # kWh chargés
    opti.subject_to(charged_energy <= max_cycles * CAPACITY_KWH)
    
    # Guess initial
    opti.set_initial(P, 0.0)
    opti.set_initial(soc, soc_init)
    
    # Solver
    opts = {'ipopt.print_level': 0, 'print_time': False,
            'ipopt.max_iter': 500, 'ipopt.tol': 1e-5}
    opti.solver('ipopt', opts)
    
    try:
        sol = opti.solve()
        P_opt = np.array(sol.value(P)).flatten()
        soc_opt = np.array(sol.value(soc)).flatten()
        revenue_val = np.sum(P_opt * prices * DT / 1000)
        
        # Convertir puissance continue → schedule discret
        schedule, bid_prices = _convert_to_schedule(P_opt, prices)
        
        return schedule, bid_prices
        
    except Exception as e:
        print(f"  ⚠️ CasADi failed: {e}, fallback simple")
        return _simple_optimize(da_prices_predicted, soc_init, max_cycles)


def _convert_to_schedule(P_opt, prices):
    """
    Convertit la puissance continue CasADi en schedule discret.
    
    P_opt > seuil  → schedule = +1 (décharge)
    P_opt < -seuil → schedule = -1 (charge)
    sinon          → schedule = 0  (idle)
    """
    N = len(P_opt)
    schedule = np.zeros(N)
    bid_prices = prices.copy()
    
    # Seuil: 10% de la puissance max pour filtrer le bruit numérique
    threshold = MAX_POWER_KW * 0.10
    
    for t in range(N):
        if P_opt[t] > threshold:
            schedule[t] = +1   # Décharge
        elif P_opt[t] < -threshold:
            schedule[t] = -1   # Charge
        # else: idle (0)
    
    return schedule, bid_prices


def _simple_optimize(da_prices_predicted, soc_init, max_cycles):
    """Fallback: tri par prix, charge aux creux, décharge aux pics."""
    n = min(len(da_prices_predicted), 96)
    prices = da_prices_predicted[:n]
    if n < 96:
        prices = np.pad(prices, (0, 96 - n), mode='edge')
    
    schedule = np.zeros(96)
    max_energy = max_cycles * CAPACITY_MWH
    n_steps = int(max_energy / STEP_MWH)
    
    sorted_idx = np.argsort(prices)
    charge_candidates = sorted_idx[:n_steps]
    discharge_candidates = sorted_idx[-n_steps:]
    
    soc = soc_init
    for t in range(96):
        if t in charge_candidates and soc + SOC_STEP <= SOC_MAX + 1e-6:
            schedule[t] = -1
            soc += SOC_STEP
        elif t in discharge_candidates and soc - SOC_STEP >= SOC_MIN - 1e-6:
            schedule[t] = +1
            soc -= SOC_STEP
    
    return schedule, prices.copy()


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 2 — CLEARING
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_clearing(da_schedule_planned, da_prices_predicted, da_prices_real):
    """Simule le clearing DA. Identique à avant."""
    n = len(da_schedule_planned)
    da_schedule_accepted = np.zeros(n)
    acceptance_mask = np.zeros(n, dtype=bool)

    n_planned_charge = 0
    n_planned_discharge = 0
    n_accepted_charge = 0
    n_accepted_discharge = 0

    for t in range(n):
        if da_schedule_planned[t] < -0.01:
            n_planned_charge += 1
            if da_prices_real[t] <= da_prices_predicted[t]:
                da_schedule_accepted[t] = -1
                acceptance_mask[t] = True
                n_accepted_charge += 1
        elif da_schedule_planned[t] > 0.01:
            n_planned_discharge += 1
            if da_prices_real[t] >= da_prices_predicted[t]:
                da_schedule_accepted[t] = +1
                acceptance_mask[t] = True
                n_accepted_discharge += 1

    report = {
        'planned_charges': n_planned_charge,
        'planned_discharges': n_planned_discharge,
        'accepted_charges': n_accepted_charge,
        'accepted_discharges': n_accepted_discharge,
        'acceptance_rate': (n_accepted_charge + n_accepted_discharge) /
                          max(1, n_planned_charge + n_planned_discharge),
    }
    return da_schedule_accepted, acceptance_mask, report


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 3 — SOC Profile + Couloir
# ═══════════════════════════════════════════════════════════════════════════════

def compute_soc_profile(da_schedule_accepted, initial_soc):
    """Simule le profil SOC en exécutant les positions DA acceptées."""
    n = len(da_schedule_accepted)
    soc = np.zeros(n + 1)
    soc[0] = initial_soc
    infeasible = []

    for t in range(n):
        if da_schedule_accepted[t] < -0.01:
            new_soc = soc[t] + SOC_STEP
            if new_soc > SOC_MAX + 1e-6:
                infeasible.append((t, 'charge', soc[t]))
                soc[t + 1] = soc[t]
            else:
                soc[t + 1] = new_soc
        elif da_schedule_accepted[t] > 0.01:
            new_soc = soc[t] - SOC_STEP
            if new_soc < SOC_MIN - 1e-6:
                infeasible.append((t, 'discharge', soc[t]))
                soc[t + 1] = soc[t]
            else:
                soc[t + 1] = new_soc
        else:
            soc[t + 1] = soc[t]

    return soc, infeasible


def compute_soc_corridor(da_schedule_accepted, initial_soc):
    """Calcule le couloir SOC pour le MPC."""
    n = len(da_schedule_accepted)
    soc_floor = np.full(n, SOC_MIN)
    soc_ceil = np.full(n, SOC_MAX)

    obligations = []
    for t in range(n):
        if da_schedule_accepted[t] < -0.01:
            obligations.append((t, 'charge', SOC_MAX - SOC_STEP))
        elif da_schedule_accepted[t] > 0.01:
            obligations.append((t, 'discharge', SOC_MIN + SOC_STEP))

    if not obligations:
        return soc_floor, soc_ceil, obligations

    for t in range(n):
        future_obligations = [(s, typ, req) for s, typ, req in obligations if s > t]
        if not future_obligations:
            continue

        for ob_step, ob_type, ob_soc_req in future_obligations:
            da_soc_delta = 0.0
            for k in range(t + 1, ob_step):
                if da_schedule_accepted[k] < -0.01:
                    da_soc_delta += SOC_STEP
                elif da_schedule_accepted[k] > 0.01:
                    da_soc_delta -= SOC_STEP

            if ob_type == 'discharge':
                floor_needed = SOC_MIN + SOC_STEP - da_soc_delta + SOC_SAFETY_MARGIN
                soc_floor[t] = max(soc_floor[t], floor_needed)
            elif ob_type == 'charge':
                ceil_needed = SOC_MAX - SOC_STEP - da_soc_delta - SOC_SAFETY_MARGIN
                soc_ceil[t] = min(soc_ceil[t], ceil_needed)

        soc_floor[t] = max(soc_floor[t], SOC_MIN)
        soc_ceil[t] = min(soc_ceil[t], SOC_MAX)

        if soc_floor[t] > soc_ceil[t]:
            mid = (soc_floor[t] + soc_ceil[t]) / 2
            soc_floor[t] = mid
            soc_ceil[t] = mid

    return soc_floor, soc_ceil, obligations


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 4 — LSTM Loader (inchangé)
# ═══════════════════════════════════════════════════════════════════════════════

class IntradayLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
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
            dropout=self.config.get('dropout', 0.3)
        ).to(device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        self.device = device
        print(f"  [LSTM ID] hidden={self.config['hidden_size']}, "
              f"{len(self.feature_cols)} features, lookback={self.lookback}, "
              f"delta_std={self.delta_std:.2f}")

    def predict_delta(self, features_sequence):
        with torch.no_grad():
            x = torch.FloatTensor(features_sequence).unsqueeze(0).to(self.device)
            return self.model(x).item() * self.delta_std


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 5 — LSTM DA Student-t
# ═══════════════════════════════════════════════════════════════════════════════

class LSTMPriceForecasterStudentT(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, forecast_horizon, dropout=0.2):
        super().__init__()
        self.forecast_horizon = forecast_horizon
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.bn = nn.BatchNorm1d(hidden_size)
        self.fc_mu = nn.Linear(hidden_size, forecast_horizon)
        self.fc_sigma = nn.Linear(hidden_size, forecast_horizon)
        self.fc_nu = nn.Linear(hidden_size, 1)
        self.softplus = nn.Softplus()

    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = self.bn(h_n[-1])
        mu = self.fc_mu(last_hidden)
        sigma = self.softplus(self.fc_sigma(last_hidden)) + 0.5
        nu = self.softplus(self.fc_nu(last_hidden)) + 2.0
        nu = nu.repeat(1, self.forecast_horizon)
        return mu, sigma, nu


def load_da_forecaster(model_path, device):
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint['config']
    model = LSTMPriceForecasterStudentT(
        input_size=config['input_size'],
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
        forecast_horizon=config['forecast_horizon'],
        dropout=config.get('dropout', 0.5)
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    scaler = checkpoint['scaler']
    y_scaler = checkpoint['y_scaler']
    print(f"  [LSTM DA] Student-t: {config['input_size']}→{config['hidden_size']}, "
          f"horizon={config['forecast_horizon']}")
    if 'metrics' in checkpoint:
        m = checkpoint['metrics']
        print(f"  MAE={m['mae']:.1f}, RMSE={m['rmse']:.1f}, Calib95={m['calibration_95']:.0f}%")
    return {'model': model, 'scaler': scaler, 'y_scaler': y_scaler, 'config': config}


def prepare_da_features(df):
    """Crée les 19 features identiques au training Student-t."""
    df = df.copy()
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime').reset_index(drop=True)

    features_dict = {}
    features_dict['price'] = df['price'].values
    for lag in [1, 2, 3, 4, 5]:
        features_dict[f'price_lag_{lag}'] = df['price'].shift(lag).bfill().values

    hour = df['datetime'].dt.hour.values + df['datetime'].dt.minute.values / 60.0
    features_dict['hour_sin'] = np.sin(2 * np.pi * hour / 24)
    features_dict['hour_cos'] = np.cos(2 * np.pi * hour / 24)
    dow = df['datetime'].dt.dayofweek.values
    features_dict['dow_sin'] = np.sin(2 * np.pi * dow / 7)
    features_dict['dow_cos'] = np.cos(2 * np.pi * dow / 7)

    for col in ['load_forecast', 'wind_onshore_forecast', 'wind_offshore_forecast', 'solar_forecast']:
        features_dict[col] = df[col].fillna(0).values if col in df.columns else np.zeros(len(df))

    wind_total = features_dict['wind_onshore_forecast'] + features_dict['wind_offshore_forecast']
    features_dict['net_load'] = features_dict['load_forecast'] - wind_total - features_dict['solar_forecast']
    features_dict['ramp'] = pd.Series(features_dict['net_load']).diff(4).abs().fillna(0).values
    features_dict['peak_hours'] = ((hour >= 18) & (hour <= 21)).astype(float)
    features_dict['is_weekend'] = (dow >= 5).astype(float)
    features_dict['rolling_volatility'] = pd.Series(df['price'].values).rolling(24, min_periods=1).std().fillna(0).values

    feature_cols = [
        'price', 'price_lag_1', 'price_lag_2', 'price_lag_3', 'price_lag_4', 'price_lag_5',
        'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
        'load_forecast', 'wind_onshore_forecast', 'wind_offshore_forecast', 'solar_forecast',
        'net_load', 'ramp', 'peak_hours', 'is_weekend', 'rolling_volatility'
    ]
    for col in feature_cols:
        df[col] = features_dict[col]
    df['date'] = df['datetime'].dt.date
    print(f"  DA features: {len(feature_cols)} colonnes, {len(df):,} lignes")
    return df, feature_cols


def predict_da_prices(da_forecaster, da_features_df, da_feature_cols, target_date):
    model = da_forecaster['model']
    scaler = da_forecaster['scaler']
    y_scaler = da_forecaster['y_scaler']
    seq_length = 96

    target_start = pd.Timestamp(target_date)
    mask_before = da_features_df['datetime'] < target_start
    input_data = da_features_df[mask_before].tail(seq_length)

    if len(input_data) < 10:
        return np.zeros(96), np.ones(96) * 20.0

    if len(input_data) < seq_length:
        n_pad = seq_length - len(input_data)
        pad_vals = input_data[da_feature_cols].iloc[[0]].values.repeat(n_pad, axis=0)
        input_data = np.vstack([pad_vals, input_data[da_feature_cols].values])
    else:
        input_data = input_data[da_feature_cols].values

    X = np.nan_to_num(input_data, nan=0.0, posinf=0.0, neginf=0.0)
    X = scaler.transform(X)
    X_tensor = torch.FloatTensor(X).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        mu, sigma, nu = model(X_tensor)
    mu = mu.cpu().numpy().flatten()[:96]
    sigma = sigma.cpu().numpy().flatten()[:96]

    mu_real = y_scaler.inverse_transform(mu.reshape(-1, 1)).flatten()
    sigma_real = sigma * y_scaler.scale_[0]

    if len(mu_real) < 96:
        mu_real = np.pad(mu_real, (0, 96 - len(mu_real)), mode='edge')
        sigma_real = np.pad(sigma_real, (0, 96 - len(sigma_real)), mode='edge')
    return mu_real, sigma_real


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 6 — ANALYSE DEMI-CYCLES (NOUVEAU)
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_half_cycles(da_schedule_accepted, current_step):
    """
    Analyse les positions DA acceptées futures pour identifier
    les demi-cycles nécessaires.
    
    Pour chaque décharge DA future → besoin de charger AVANT
    Pour chaque charge DA future → besoin de décharger AVANT
    
    Returns:
        half_cycles: list de dict {
            'da_step': quand la position DA s'exécute,
            'da_action': 'charge' ou 'discharge',
            'mpc_action': 'charge' ou 'discharge' (ce que le MPC doit faire),
            'urgency': nombre de pas libres avant la position DA,
            'deadline': dernier pas pour agir
        }
    """
    n = len(da_schedule_accepted)
    half_cycles = []
    
    for t in range(current_step + 1, n):
        if abs(da_schedule_accepted[t]) < 0.01:
            continue
            
        # Compter les pas LIBRES entre current_step et t
        free_steps = 0
        for k in range(current_step + 1, t):
            if abs(da_schedule_accepted[k]) < 0.01:
                free_steps += 1
        
        if da_schedule_accepted[t] > 0.01:  # Décharge DA à venir
            half_cycles.append({
                'da_step': t,
                'da_action': 'discharge',
                'mpc_action': 'charge',   # MPC doit charger avant
                'urgency': t - current_step,
                'free_steps': free_steps,
            })
        elif da_schedule_accepted[t] < -0.01:  # Charge DA à venir
            half_cycles.append({
                'da_step': t,
                'da_action': 'charge',
                'mpc_action': 'discharge',  # MPC doit décharger avant
                'urgency': t - current_step,
                'free_steps': free_steps,
            })
    
    return half_cycles


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 7 — MPC DÉCISION DEMI-CYCLE (NOUVEAU)
# ═══════════════════════════════════════════════════════════════════════════════

def mpc_half_cycle_decision(soc, current_price, da_price_at_target,
                            predicted_delta, half_cycle, soc_floor, soc_ceil,
                            confidence):
    """
    Décision MPC pour un demi-cycle.
    
    Le trade est DÉJÀ DÉCIDÉ (on doit charger ou décharger pour préparer le DA).
    La question est: MAINTENANT ou ATTENDRE?
    
    Args:
        soc: SOC actuel
        current_price: prix ID actuel
        da_price_at_target: prix DA de la position cible
        predicted_delta: delta prix prédit par LSTM (€/MWh)
        half_cycle: dict de analyze_half_cycles
        soc_floor, soc_ceil: limites SOC
        confidence: abs(predicted_delta) / delta_std — confiance LSTM
    
    Returns:
        action_mw: puissance (négatif=charge, positif=décharge)
        action_type: string descriptif
        reason: pourquoi cette décision
    """
    mpc_action = half_cycle['mpc_action']
    urgency = half_cycle['urgency']
    
    can_charge = soc + SOC_STEP <= soc_ceil + 1e-6
    can_discharge = soc - SOC_STEP >= soc_floor - 1e-6
    
    if mpc_action == 'charge':
        # On DOIT charger avant une décharge DA
        if not can_charge:
            return 0.0, 'idle', 'cannot_charge_soc_full'
        
        # Profit du demi-cycle: on achète à prix ID, on vendra à prix DA
        half_cycle_profit = (da_price_at_target * EFF_DISCHARGE - 
                            current_price / EFF_CHARGE) * STEP_MWH
        
        if urgency <= 2:
            # URGENT: charge maintenant, pas le choix
            if half_cycle_profit > 0:
                return -POWER_MW, 'halfcycle_charge_urgent', f'profit={half_cycle_profit:.1f}€'
            else:
                # Même à perte, on doit charger pour honorer le DA
                return -POWER_MW, 'correction_charge', f'forced, loss={half_cycle_profit:.1f}€'
        
        if urgency <= 8:
            # Le LSTM dit "le prix va baisser" → attendre
            if predicted_delta < 0 and confidence > 0.3:
                return 0.0, 'idle', 'waiting_lower_price'
            
            # Le prix actuel est bon (en-dessous du prix DA)
            if half_cycle_profit > STEP_MWH * current_price * HALF_CYCLE_LOSS:
                return -POWER_MW, 'halfcycle_charge', f'profit={half_cycle_profit:.1f}€'
            
            return 0.0, 'idle', 'price_not_good_enough'
        
        # Pas urgent (>8 pas): attendre sauf si très bon prix
        if half_cycle_profit > STEP_MWH * current_price * HALF_CYCLE_LOSS * 2:
            return -POWER_MW, 'halfcycle_charge_early', f'great_price, profit={half_cycle_profit:.1f}€'
        
        return 0.0, 'idle', 'not_urgent'
    
    elif mpc_action == 'discharge':
        # On DOIT décharger avant une charge DA
        if not can_discharge:
            return 0.0, 'idle', 'cannot_discharge_soc_low'
        
        # Profit: on vend à prix ID, on rachètera à prix DA
        half_cycle_profit = (current_price * EFF_DISCHARGE - 
                            da_price_at_target / EFF_CHARGE) * STEP_MWH
        
        if urgency <= 2:
            if half_cycle_profit > 0:
                return +POWER_MW, 'halfcycle_discharge_urgent', f'profit={half_cycle_profit:.1f}€'
            else:
                return +POWER_MW, 'correction_discharge', f'forced, loss={half_cycle_profit:.1f}€'
        
        if urgency <= 8:
            if predicted_delta > 0 and confidence > 0.3:
                return 0.0, 'idle', 'waiting_higher_price'
            
            if half_cycle_profit > STEP_MWH * current_price * HALF_CYCLE_LOSS:
                return +POWER_MW, 'halfcycle_discharge', f'profit={half_cycle_profit:.1f}€'
            
            return 0.0, 'idle', 'price_not_good_enough'
        
        if half_cycle_profit > STEP_MWH * current_price * HALF_CYCLE_LOSS * 2:
            return +POWER_MW, 'halfcycle_discharge_early', f'great_price, profit={half_cycle_profit:.1f}€'
        
        return 0.0, 'idle', 'not_urgent'
    
    return 0.0, 'idle', 'unknown'


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 8 — MEAN REVERSION OPPORTUNISTE (NOUVEAU)
# ═══════════════════════════════════════════════════════════════════════════════

MEAN_REVERSION_THRESHOLD = 30.0  # €/MWh minimum spread ID-DA

def mpc_mean_reversion_decision(soc, current_price_id, current_price_da,
                                 soc_floor, soc_ceil, hour):
    """
    Trade opportuniste basé sur le mean reversion ID vs DA.
    
    Seulement pendant les fenêtres de volatilité:
      - 6h-9h (morning ramp)
      - 11h-14h (solar peak)
      - 17h-20h (evening peak)
    
    Logique:
      - Prix ID << Prix DA (spread < -10€) → acheter (prix va remonter)
      - Prix ID >> Prix DA (spread > +10€) → vendre (prix va redescendre)
    """
    # Fenêtres de volatilité
    in_volatile_window = (6 <= hour <= 9) or (11 <= hour <= 14) or (17 <= hour <= 20)
    if not in_volatile_window:
        return 0.0, 'idle', 'outside_volatile_window'
    
    spread = current_price_id - current_price_da
    
    can_charge = soc + SOC_STEP <= soc_ceil + 1e-6
    can_discharge = soc - SOC_STEP >= soc_floor - 1e-6
    
    # Spread très négatif: prix ID bien en-dessous du DA → acheter
    if spread < -MEAN_REVERSION_THRESHOLD and can_charge:
        expected_profit = abs(spread) * STEP_MWH * ROUND_TRIP_EFF
        min_required = STEP_MWH * abs(current_price_id) * (1 - ROUND_TRIP_EFF) * 2
        if expected_profit > min_required:
            return -POWER_MW, 'meanrev_charge', f'spread={spread:.1f}€'
    
    # Spread très positif: prix ID bien au-dessus du DA → vendre
    if spread > MEAN_REVERSION_THRESHOLD and can_discharge:
        expected_profit = abs(spread) * STEP_MWH * ROUND_TRIP_EFF
        min_required = STEP_MWH * abs(current_price_id) * (1 - ROUND_TRIP_EFF) * 2
        if expected_profit > min_required:
            return +POWER_MW, 'meanrev_discharge', f'spread={spread:.1f}€'
    
    return 0.0, 'idle', 'spread_too_small'


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 9 — SIMULATION JOURNÉE (RÉÉCRIT)
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_day_post_clearing(
    forecaster, id_features_df, feature_cols,
    da_schedule_planned, da_prices_predicted, da_prices_real,
    day_id_prices, day_id_indices,
    initial_soc,
    n_scenarios=50, horizon=8,
    max_id_cycles=3.5,
):
    """
    Simulation avec demi-cycles + mean reversion.
    """
    lookback = forecaster.lookback
    delta_std = forecaster.delta_std
    n_steps = len(day_id_prices)

    # ─── ÉTAPE 1: Clearing ───
    da_accepted, acceptance_mask, clearing_report = simulate_clearing(
        da_schedule_planned, da_prices_predicted, da_prices_real)

    if n_steps < len(da_accepted):
        da_accepted_id = da_accepted[:n_steps]
    else:
        da_accepted_id = np.pad(da_accepted, (0, n_steps - len(da_accepted)), mode='constant')

    # ─── ÉTAPE 2: SOC profile ───
    soc_planned, infeasible = compute_soc_profile(da_accepted_id, initial_soc)

    # ─── ÉTAPE 3: Couloir SOC ───
    soc_floor, soc_ceil, obligations = compute_soc_corridor(da_accepted_id, initial_soc)
    if len(soc_floor) < n_steps:
        soc_floor = np.pad(soc_floor, (0, n_steps - len(soc_floor)), constant_values=SOC_MIN)
        soc_ceil = np.pad(soc_ceil, (0, n_steps - len(soc_ceil)), constant_values=SOC_MAX)

    # ─── DA steps lookup ───
    da_steps = set()
    for i in range(n_steps):
        if i < len(da_accepted_id) and abs(da_accepted_id[i]) > 0.01:
            da_steps.add(i)

    # ─── Extraire prix DA pour ce jour ───
    da_prices_day = da_prices_real[:min(n_steps, len(da_prices_real))]
    if len(da_prices_day) < n_steps:
        da_prices_day = np.pad(da_prices_day, (0, n_steps - len(da_prices_day)), mode='edge')

    # ─── ÉTAPE 4: Boucle MPC ───
    soc = initial_soc
    da_profit = 0.0
    id_profit = 0.0
    id_energy = 0.0
    max_energy = max_id_cycles * CAPACITY_MWH

    n_da_executed = 0
    n_da_failed = 0
    n_corrections = 0
    n_halfcycles = 0
    n_meanrev = 0
    n_trades = 0
    n_correct_dir = 0
    n_total_dir_checks = 0
    actions_log = []

    for i in range(n_steps):

        # ═══ Position DA acceptée → exécution obligatoire ═══
        if i in da_steps:
            if da_accepted_id[i] < -0.01:  # Charge DA
                if soc + SOC_STEP <= SOC_MAX + 1e-6:
                    cost = STEP_MWH / EFF_CHARGE * da_prices_real[min(i, len(da_prices_real)-1)]
                    da_profit -= cost
                    soc += SOC_STEP
                    n_da_executed += 1
                    actions_log.append((i, 'da_charge', soc, da_prices_real[min(i, len(da_prices_real)-1)]))
                else:
                    n_da_failed += 1
            elif da_accepted_id[i] > 0.01:  # Décharge DA
                if soc - SOC_STEP >= SOC_MIN - 1e-6:
                    revenue = STEP_MWH * EFF_DISCHARGE * da_prices_real[min(i, len(da_prices_real)-1)]
                    da_profit += revenue
                    soc -= SOC_STEP
                    n_da_executed += 1
                    actions_log.append((i, 'da_discharge', soc, da_prices_real[min(i, len(da_prices_real)-1)]))
                else:
                    n_da_failed += 1
            continue

        # ═══ Pas libre → MPC demi-cycle + mean reversion ═══
        if id_energy >= max_energy:
            continue

        global_idx = day_id_indices[i] if i < len(day_id_indices) else -1
        if global_idx < lookback or global_idx < 0:
            continue

        feat_start = global_idx - lookback
        feat_end = global_idx
        if feat_end > len(id_features_df):
            continue

        try:
            features = id_features_df[feature_cols].values[feat_start:feat_end]
            if features.shape[0] != lookback:
                continue

            # ─── Prédiction LSTM (timing optimizer) ───
            predicted_delta = forecaster.predict_delta(features)
            confidence = abs(predicted_delta) / (delta_std + 1e-6)

            floor_i = soc_floor[min(i, len(soc_floor)-1)]
            ceil_i = soc_ceil[min(i, len(soc_ceil)-1)]
            current_hour = (i * 15 // 60) % 24  # heure approximative

            action_mw = 0.0
            action_type = 'idle'

            # ─── PRIORITÉ 1: Demi-cycles pour positions DA ───
            half_cycles = analyze_half_cycles(da_accepted_id, i)
            
            if half_cycles:
                # Prendre le plus urgent
                hc = half_cycles[0]
                da_step = hc['da_step']
                da_price = da_prices_day[min(da_step, len(da_prices_day)-1)]
                
                action_mw, action_type, reason = mpc_half_cycle_decision(
                    soc, day_id_prices[i], da_price,
                    predicted_delta, hc, floor_i, ceil_i,
                    confidence
                )

            # ─── PRIORITÉ 2: Mean reversion opportuniste ───
            if abs(action_mw) < 0.01:
                action_mw, action_type, reason = mpc_mean_reversion_decision(
                    soc, day_id_prices[i], da_prices_day[min(i, len(da_prices_day)-1)],
                    floor_i, ceil_i, current_hour
                )

            # ─── Exécution ───
            if action_mw < -0.01:  # Charge MPC
                if soc + SOC_STEP <= ceil_i + 1e-6:
                    cost = STEP_MWH / EFF_CHARGE * day_id_prices[i]
                    id_profit -= cost
                    soc += SOC_STEP
                    id_energy += STEP_MWH
                    
                    if 'correction' in action_type:
                        n_corrections += 1
                    elif 'halfcycle' in action_type:
                        n_halfcycles += 1
                    elif 'meanrev' in action_type:
                        n_meanrev += 1
                    n_trades += 1
                    
                    # Direction check (charge = prix monte?)
                    future_window = min(i + 4, n_steps)
                    if future_window > i + 1:
                        future_avg = day_id_prices[i+1:future_window].mean()
                        if future_avg > day_id_prices[i]:
                            n_correct_dir += 1
                        n_total_dir_checks += 1
                    
                    actions_log.append((i, action_type, soc, day_id_prices[i]))

            elif action_mw > 0.01:  # Décharge MPC
                if soc - SOC_STEP >= floor_i - 1e-6:
                    revenue = STEP_MWH * EFF_DISCHARGE * day_id_prices[i]
                    id_profit += revenue
                    soc -= SOC_STEP
                    id_energy += STEP_MWH
                    
                    if 'correction' in action_type:
                        n_corrections += 1
                    elif 'halfcycle' in action_type:
                        n_halfcycles += 1
                    elif 'meanrev' in action_type:
                        n_meanrev += 1
                    n_trades += 1
                    
                    future_window = min(i + 4, n_steps)
                    if future_window > i + 1:
                        future_avg = day_id_prices[i+1:future_window].mean()
                        if future_avg < day_id_prices[i]:
                            n_correct_dir += 1
                        n_total_dir_checks += 1
                    
                    actions_log.append((i, action_type, soc, day_id_prices[i]))

        except Exception:
            continue

    dir_acc = n_correct_dir / max(n_total_dir_checks, 1)

    return {
        'da_profit': da_profit,
        'id_profit': id_profit,
        'total_profit': da_profit + id_profit,
        'soc_final': soc,
        'n_da_executed': n_da_executed,
        'n_da_failed': n_da_failed,
        'n_corrections': n_corrections,
        'n_halfcycles': n_halfcycles,
        'n_meanrev': n_meanrev,
        'n_trades': n_trades,
        'direction_acc': dir_acc,
        'id_energy': id_energy,
        'clearing_report': clearing_report,
        'actions_log': actions_log,
        'corridor_width_avg': np.mean(soc_ceil[:min(n_steps, len(da_accepted))] - 
                                       soc_floor[:min(n_steps, len(da_accepted))]),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 10 — Features ID (inchangé)
# ═══════════════════════════════════════════════════════════════════════════════

def robust_normalize(values, p_low=None, p_high=None, low_pct=2, high_pct=98):
    if p_low is None:
        p_low = np.percentile(values, low_pct)
    if p_high is None:
        p_high = np.percentile(values, high_pct)
    clipped = np.clip(values, p_low, p_high)
    return (clipped - p_low) / (p_high - p_low + 1e-6), float(p_low), float(p_high)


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
        if df['timestamp'].dt.tz is not None and da_tmp['timestamp'].dt.tz is None:
            da_tmp['timestamp'] = da_tmp['timestamp'].dt.tz_localize(df['timestamp'].dt.tz)
        elif df['timestamp'].dt.tz is None and da_tmp['timestamp'].dt.tz is not None:
            da_tmp['timestamp'] = da_tmp['timestamp'].dt.tz_localize(None)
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

    df['date'] = df['timestamp'].dt.date
    return df, delta_std


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='MPC-CVaR v2 — Half-Cycle + CasADi')
    parser.add_argument('--da_data', required=True)
    parser.add_argument('--id_data', required=True)
    parser.add_argument('--id_model', required=True)
    parser.add_argument('--da_model', default='../models/lstm_studentt_20260202_163420.pt')
    parser.add_argument('--da_features', default='prices_with_forecasts_ML.csv')
    parser.add_argument('--days', type=int, default=60)
    parser.add_argument('--horizon', type=int, default=8)
    parser.add_argument('--n_scenarios', type=int, default=50)
    parser.add_argument('--max_da_cycles', type=float, default=3.0)
    parser.add_argument('--max_id_cycles', type=float, default=3.5)
    parser.add_argument('--use_casadi', action='store_true', default=True,
                        help='Use CasADi optimizer (default: True)')
    parser.add_argument('--no_casadi', action='store_true',
                        help='Disable CasADi, use simple optimizer')
    args = parser.parse_args()

    use_casadi = args.use_casadi and not args.no_casadi

    print("=" * 70)
    print("  MPC-CVaR v2 — HALF-CYCLE + CasADi DA")
    print(f"  Batterie: {CAPACITY_KWH}kWh / {MAX_POWER_KW}kW")
    print(f"  SOC: {SOC_MIN:.0%}-{SOC_MAX:.0%} | η={EFF_CHARGE:.0%}/{EFF_DISCHARGE:.0%}")
    print(f"  SOC_STEP: {SOC_STEP:.2f} ({SOC_STEP:.0%})")
    print(f"  DA optimizer: {'CasADi' if use_casadi else 'Simple'}")
    print(f"  ID strategy: Half-cycles + Mean reversion (seuil={MEAN_REVERSION_THRESHOLD}€)")
    print("=" * 70)

    # ─── [1/5] DA data ───
    print("\n[1/5] DA data...")
    da_df = pd.read_csv(args.da_data)
    da_df['datetime'] = pd.to_datetime(da_df['datetime'])
    da_df['date'] = da_df['datetime'].dt.date

    # ─── [2/5] ID data ───
    print("[2/5] ID data...")
    id_df = pd.read_csv(args.id_data)
    id_df['timestamp'] = pd.to_datetime(id_df['timestamp'])
    if 'price' not in id_df.columns and 'price_intraday' in id_df.columns:
        id_df['price'] = id_df['price_intraday']

    # ─── [3/5] Features ID ───
    print("[3/5] Features ID...")
    id_features_df, delta_std = prepare_id_features(id_df, da_df)
    print(f"  {len(id_features_df):,} lignes, delta_std={delta_std:.2f}")

    # ─── [4/5] LSTM ID ───
    print("[4/5] LSTM ID...")
    forecaster = LSTMForecaster(args.id_model, DEVICE)
    id_feature_cols = forecaster.feature_cols

    missing = [c for c in id_feature_cols if c not in id_features_df.columns]
    if missing:
        print(f"  ⚠️ Missing ID features: {missing}")
        return

    # ─── [5/5] LSTM DA Student-t + Features ───
    print("[5/5] LSTM DA Student-t forecaster...")
    da_forecaster = load_da_forecaster(args.da_model, DEVICE)

    da_raw_df = pd.read_csv(args.da_features)
    da_features_df, da_feature_cols = prepare_da_features(da_raw_df)

    expected = da_forecaster['config']['input_size']
    actual = len(da_feature_cols)
    if actual != expected:
        print(f"  ⚠️ Features mismatch: CSV a {actual}, modèle attend {expected}")
        return
    print(f"  ✅ {actual} features OK")

    # ─── Dates communes ───
    da_dates = set(da_df['date'].unique())
    id_dates = set(id_features_df['date'].unique())
    da_feat_dates = set(da_features_df['date'].unique())
    common_dates = sorted(da_dates & id_dates & da_feat_dates)
    eval_dates = common_dates[-args.days:]

    print(f"\n  Simulation: {len(eval_dates)} jours ({eval_dates[0]} → {eval_dates[-1]})")
    print(f"\n  {'Date':>12} | {'DA€':>7} | {'ID€':>7} | {'Tot€':>7} | "
          f"{'DA_ok':>5} | {'Fail':>4} | {'½cyc':>4} | {'MRev':>4} | {'Corr':>4} | {'Dir%':>5}")
    print(f"  {'-'*85}")

    results = []
    soc_carry = SOC_INIT  # Persiste de jour en jour

    for day_i, date in enumerate(eval_dates):
        day_da = da_df[da_df['date'] == date].sort_values('datetime')
        day_id = id_features_df[id_features_df['date'] == date].sort_values('timestamp')

        if len(day_da) < 20 or len(day_id) < 20:
            continue

        da_prices_real = day_da['price'].values
        if len(da_prices_real) < 96:
            da_prices_real = np.pad(da_prices_real, (0, 96 - len(da_prices_real)), mode='edge')
        da_prices_real = da_prices_real[:96]

        # ── Prix DA prédits ──
        da_prices_predicted, da_sigma = predict_da_prices(
            da_forecaster, da_features_df, da_feature_cols, date)

        # ── Plan DA (CasADi ou simple) ──
        if use_casadi:
            da_schedule_planned, bid_prices = create_da_plan_casadi(
                da_prices_predicted, soc_carry, args.max_da_cycles)
        else:
            da_schedule_planned, bid_prices = _simple_optimize(
                da_prices_predicted, soc_carry, args.max_da_cycles)

        # ── Simulation jour ──
        day_id_prices = day_id['price'].values
        day_id_indices = day_id.index.values

        result = simulate_day_post_clearing(
            forecaster, id_features_df, id_feature_cols,
            da_schedule_planned, bid_prices, da_prices_real,
            day_id_prices, day_id_indices,
            initial_soc=soc_carry,
            n_scenarios=args.n_scenarios,
            horizon=args.horizon,
            max_id_cycles=args.max_id_cycles
        )

        soc_carry = result['soc_final']  # ← SOC persiste

        result['date'] = date
        result['da_sigma_mean'] = da_sigma.mean()
        result['soc_start'] = soc_carry
        results.append(result)

        if day_i % 5 == 0:
            print(f"  {str(date):>12} | {result['da_profit']:>+7.1f} | "
                  f"{result['id_profit']:>+7.1f} | {result['total_profit']:>+7.1f} | "
                  f"{result['n_da_executed']:>5} | {result['n_da_failed']:>4} | "
                  f"{result['n_halfcycles']:>4} | {result['n_meanrev']:>4} | "
                  f"{result['n_corrections']:>4} | "
                  f"{result['direction_acc']:>4.0%}")

    # ═══════════════════════════════════════════════════════════════════════
    # RÉSULTATS
    # ═══════════════════════════════════════════════════════════════════════
    if not results:
        print("  Aucun résultat!")
        return

    res_df = pd.DataFrame(results)
    n = len(res_df)

    da_avg = res_df['da_profit'].mean()
    id_avg = res_df['id_profit'].mean()
    total_avg = res_df['total_profit'].mean()
    halfcycles_avg = res_df['n_halfcycles'].mean()
    meanrev_avg = res_df['n_meanrev'].mean()
    corrections_avg = res_df['n_corrections'].mean()
    trades_avg = res_df['n_trades'].mean()
    dir_avg = res_df['direction_acc'].mean()
    corridor_avg = res_df['corridor_width_avg'].mean()
    sigma_avg = res_df['da_sigma_mean'].mean()
    acceptance_rates = [r['clearing_report']['acceptance_rate'] for r in results]

    print(f"\n{'='*70}")
    print(f"  RÉSULTATS — MPC-CVaR v2 HALF-CYCLE + CasADi")
    print(f"  {CAPACITY_KWH}kWh/{MAX_POWER_KW}kW | SOC {SOC_MIN:.0%}-{SOC_MAX:.0%}")
    print(f"{'='*70}")
    print(f"  ─── DA ───")
    print(f"  Optimizer           : {'CasADi' if use_casadi else 'Simple'}")
    print(f"  Incertitude σ       : {sigma_avg:.1f} €/MWh")
    print(f"  Taux acceptance     : {np.mean(acceptance_rates):.1%}")
    print(f"  DA failed           : {res_df['n_da_failed'].mean():.1f}/jour")
    print(f"  ─── PROFITS ───")
    print(f"  DA profit           : {da_avg:+.2f} €/jour ({da_avg*365:+,.0f} €/an)")
    print(f"  ID profit           : {id_avg:+.2f} €/jour ({id_avg*365:+,.0f} €/an)")
    print(f"  TOTAL               : {total_avg:+.2f} €/jour ({total_avg*365:+,.0f} €/an)")
    total_pos = (res_df['total_profit'] > 0).sum()
    print(f"  Jours positifs      : {total_pos}/{n}")
    print(f"  ─── MPC INTRADAY ───")
    print(f"  Demi-cycles/jour    : {halfcycles_avg:.1f} (pré-positionnement DA)")
    print(f"  Mean reversion/jour : {meanrev_avg:.1f} (opportuniste)")
    print(f"  Corrections/jour    : {corrections_avg:.1f} (SOC forcé)")
    print(f"  Total trades/jour   : {trades_avg:.1f}")
    print(f"  Direction accuracy  : {dir_avg:.1%}")
    print(f"  Couloir SOC moyen   : {corridor_avg:.2f}")
    print(f"{'='*70}")

    # ─── Plot ───
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f'MPC-CVaR v2 Half-Cycle ({CAPACITY_KWH}kWh/{MAX_POWER_KW}kW)\n'
                 f'DA: {da_avg:+.1f}€/j | ID: {id_avg:+.1f}€/j | Total: {total_avg:+.1f}€/j\n'
                 f'½cyc: {halfcycles_avg:.1f}/j | MRev: {meanrev_avg:.1f}/j | Corr: {corrections_avg:.1f}/j',
                 fontsize=13, fontweight='bold')

    ax = axes[0, 0]
    ax.bar(range(n), res_df['da_profit'], alpha=0.6, label='DA', color='steelblue')
    ax.bar(range(n), res_df['id_profit'], alpha=0.6, label='ID', color='orange',
           bottom=res_df['da_profit'].clip(lower=0))
    ax.axhline(total_avg, color='red', linewidth=2, linestyle='--', label=f'Total={total_avg:+.1f}€')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_title('PnL / jour'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(np.cumsum(res_df['total_profit']), 'b-', linewidth=2, label='Total')
    ax.plot(np.cumsum(res_df['da_profit']), 'g--', alpha=0.5, label='DA seul')
    ax.plot(np.cumsum(res_df['id_profit']), 'r--', alpha=0.5, label='ID seul')
    ax.set_title('PnL cumulé'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    trade_types = ['n_halfcycles', 'n_meanrev', 'n_corrections']
    colors = ['#42a5f5', '#66bb6a', '#ef5350']
    bottom = np.zeros(n)
    for col, color in zip(trade_types, colors):
        ax.bar(range(n), res_df[col], alpha=0.7, color=color, bottom=bottom,
               label=col.replace('n_', ''))
        bottom += res_df[col].values
    ax.set_title('Actions MPC / jour'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.hist(acceptance_rates, bins=20, color='#42a5f5', alpha=0.7, edgecolor='white')
    ax.axvline(np.mean(acceptance_rates), color='red', linewidth=2,
               label=f'Moy: {np.mean(acceptance_rates):.0%}')
    ax.set_title('Taux acceptance DA'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    soc_starts = [r.get('soc_start', 0.5) for r in results]
    ax.plot(soc_starts, 'b-', linewidth=1.5, label='SOC début de jour')
    ax.axhline(SOC_MIN, color='red', linestyle='--', alpha=0.5)
    ax.axhline(SOC_MAX, color='red', linestyle='--', alpha=0.5)
    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.3)
    ax.set_title('SOC carry-over'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    ax.scatter(res_df['da_profit'], res_df['id_profit'], alpha=0.5, c='steelblue', s=50)
    ax.axhline(0, color='gray', linewidth=0.5); ax.axvline(0, color='gray', linewidth=0.5)
    ax.set_xlabel('DA profit (€)'); ax.set_ylabel('ID profit (€)')
    ax.set_title('DA vs ID profit'); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('mpc_v2_halfcycle_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [PLOT] mpc_v2_halfcycle_results.png")


if __name__ == '__main__':
    main()