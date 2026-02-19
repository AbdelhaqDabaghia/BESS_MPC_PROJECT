"""
=============================================================================
 mpc_cvar_directional.py — v3 RE-OPTIMISATION POST-CLEARING

 Architecture:
   Soir J-1:
     1. LSTM DA Student-t → 96 prix prédits
     2. CasADi DA(prix prédits, soc_carry) → da_schedule_planned
     
   Jour J (après clearing):
     3. Clearing → positions DA acceptées (verrouillées)
     4. CasADi RE-OPTIMISE:
        - Positions DA acceptées = contraintes fixes
        - Optimise les pas libres pour préparer le SOC
        - Résultat: plan COMPLET faisable
     5. Exécuter le plan re-optimisé pas à pas (prix réels)
     
   Intraday (sur les pas idle du plan):
     6. MPC = UNIQUEMENT profit (mean reversion)
        - Pas d'ajustement SOC (déjà garanti par le plan)
        - Trade seulement si spread > seuil ET SOC a de la marge
     
     7. soc_carry = SOC final réel → jour suivant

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

CAPACITY_KWH = 2000
MAX_POWER_KW = 800
SOC_MIN = 0.20
SOC_MAX = 0.80
SOC_INIT = 0.50
EFF_CHARGE = 0.95
EFF_DISCHARGE = 0.95
DT = 0.25  # 15 min

CAPACITY_MWH = CAPACITY_KWH / 1000           # 0.9
POWER_MW = MAX_POWER_KW / 1000               # 0.9
STEP_MWH = POWER_MW * DT                     # 0.225
SOC_STEP = STEP_MWH / CAPACITY_MWH           # 0.25
SOC_USABLE = SOC_MAX - SOC_MIN               # 0.60

ROUND_TRIP_EFF = EFF_CHARGE * EFF_DISCHARGE   # 0.9025
MEAN_REVERSION_THRESHOLD = 35.0  # € spread minimum pour trade opportuniste


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 1 — CasADi DA Optimizer (plan initial sur prix prédits)
# ═══════════════════════════════════════════════════════════════════════════════

def create_da_plan_casadi(da_prices_predicted, soc_init, max_cycles=3):
    """Plan DA initial sur prix PRÉDITS."""
    try:
        import casadi as ca
        return _casadi_optimize(da_prices_predicted, soc_init, max_cycles)
    except ImportError:
        print("  ⚠️ CasADi non disponible, fallback simple")
        return _simple_optimize(da_prices_predicted, soc_init, max_cycles)


def _casadi_optimize(prices, soc_init, max_cycles, locked_steps=None):
    """
    Optimisation CasADi.
    
    locked_steps: dict {step: power_kw} — positions DA verrouillées
                  Si None, toutes les positions sont libres (plan DA initial)
    
    Objectif: maximiser revenu - pénalité SOC extrêmes
    La pénalité SOC pousse CasADi à garder le SOC proche du centre (0.50),
    ce qui produit des plans qui alternent charge/décharge naturellement
    et nécessitent moins de préparation après clearing.
    """
    import casadi as ca
    
    N = min(len(prices), 96)
    prices = np.array(prices[:N], dtype=float)
    if N < 96:
        prices = np.pad(prices, (0, 96 - N), mode='edge')
        N = 96
    
    if locked_steps is None:
        locked_steps = {}
    
    soc_init = np.clip(soc_init, SOC_MIN, SOC_MAX)
    SOC_CENTER = (SOC_MIN + SOC_MAX) / 2  # 0.50
    
    opti = ca.Opti()
    
    P = opti.variable(N)
    soc = opti.variable(N + 1)
    
    # SLACK VARIABLES — jamais infaisable
    slack_low = opti.variable(N + 1)
    slack_high = opti.variable(N + 1)
    SLACK_PENALTY = 1e4
    
    # ── Objectif multi-critère ──
    # 1. Maximiser revenu
    revenue = ca.sum1(P * prices) * DT / 1000
    
    # 2. Pénaliser les SOC extrêmes (proche des bornes = besoin de prep)
    #    Quadratique: plus le SOC s'éloigne du centre, plus ça coûte
    #    Poids calibré: ~5% du revenu typique pour ne pas trop dégrader le profit
    soc_deviation = 0
    for t in range(N + 1):
        soc_deviation += (soc[t] - SOC_CENTER) ** 2
    SOC_PENALTY = 0.5  # Poids faible — influence le choix, ne domine pas
    
    # 3. Pénalité slack (contraintes soft)
    slack_penalty = SLACK_PENALTY * (ca.sum1(slack_low) + ca.sum1(slack_high))
    
    opti.minimize(-revenue + SOC_PENALTY * soc_deviation + slack_penalty)
    
    # SOC initial
    opti.subject_to(soc[0] == soc_init)
    
    for t in range(N):
        opti.subject_to(soc[t+1] == soc[t] - P[t] * DT / CAPACITY_KWH)
        
        if t in locked_steps:
            opti.subject_to(P[t] == locked_steps[t])
        else:
            opti.subject_to(P[t] >= -MAX_POWER_KW)
            opti.subject_to(P[t] <= MAX_POWER_KW)
    
    # SOC: contraintes SOFT avec slacks
    for t in range(N + 1):
        opti.subject_to(slack_low[t] >= 0)
        opti.subject_to(slack_high[t] >= 0)
        opti.subject_to(soc[t] >= SOC_MIN - slack_low[t])
        opti.subject_to(soc[t] <= SOC_MAX + slack_high[t])
    
    # SOC terminal = SOC initial (seulement pour plan DA initial)
    if not locked_steps:
        opti.subject_to(soc[N] == soc_init)
    
    # Limite de cycles
    charged_energy = ca.sum1(ca.fmax(-P, 0)) * DT
    opti.subject_to(charged_energy <= max_cycles * CAPACITY_KWH)
    
    # Guess initial
    opti.set_initial(P, 0.0)
    for t in range(N + 1):
        opti.set_initial(soc[t], soc_init)
    opti.set_initial(slack_low, 0.0)
    opti.set_initial(slack_high, 0.0)
    
    opts = {'ipopt.print_level': 0, 'print_time': False,
            'ipopt.max_iter': 1000, 'ipopt.tol': 1e-4,
            'ipopt.acceptable_tol': 1e-3,
            'ipopt.warm_start_init_point': 'yes'}
    opti.solver('ipopt', opts)
    
    try:
        sol = opti.solve()
        P_opt = np.array(sol.value(P)).flatten()
        soc_opt = np.array(sol.value(soc)).flatten()
        schedule, bid_prices = _convert_to_schedule(P_opt, prices)
        return schedule, bid_prices
    except Exception as e:
        print(f"  ⚠️ CasADi failed: {e}")
        return _simple_optimize(prices, soc_init, max_cycles)


def _convert_to_schedule(P_opt, prices):
    """Convertit puissance continue → schedule discret."""
    N = len(P_opt)
    schedule = np.zeros(N)
    threshold = MAX_POWER_KW * 0.10
    
    for t in range(N):
        if P_opt[t] > threshold:
            schedule[t] = +1
        elif P_opt[t] < -threshold:
            schedule[t] = -1
    
    return schedule, prices.copy()


def _simple_optimize(prices, soc_init, max_cycles):
    """Fallback sans CasADi."""
    prices = np.array(prices[:96])
    if len(prices) < 96:
        prices = np.pad(prices, (0, 96 - len(prices)), mode='edge')
    
    schedule = np.zeros(96)
    n_steps = int(max_cycles * CAPACITY_MWH / STEP_MWH)
    sorted_idx = np.argsort(prices)
    
    soc = soc_init
    for t in range(96):
        if t in sorted_idx[:n_steps] and soc + SOC_STEP <= SOC_MAX + 1e-6:
            schedule[t] = -1
            soc += SOC_STEP
        elif t in sorted_idx[-n_steps:] and soc - SOC_STEP >= SOC_MIN - 1e-6:
            schedule[t] = +1
            soc -= SOC_STEP
    
    return schedule, prices.copy()


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 2 — CLEARING
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_clearing(da_schedule_planned, da_prices_predicted, da_prices_real):
    """Simule le clearing DA."""
    n = len(da_schedule_planned)
    da_schedule_accepted = np.zeros(n)
    acceptance_mask = np.zeros(n, dtype=bool)
    n_planned, n_accepted = 0, 0

    for t in range(n):
        if da_schedule_planned[t] < -0.01:
            n_planned += 1
            if da_prices_real[t] <= da_prices_predicted[t]:
                da_schedule_accepted[t] = -1
                acceptance_mask[t] = True
                n_accepted += 1
        elif da_schedule_planned[t] > 0.01:
            n_planned += 1
            if da_prices_real[t] >= da_prices_predicted[t]:
                da_schedule_accepted[t] = +1
                acceptance_mask[t] = True
                n_accepted += 1

    report = {
        'planned': n_planned,
        'accepted': n_accepted,
        'acceptance_rate': n_accepted / max(1, n_planned),
    }
    return da_schedule_accepted, acceptance_mask, report


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 3 — RE-OPTIMISATION POST-CLEARING (NOUVEAU)
# ═══════════════════════════════════════════════════════════════════════════════

def reoptimize_post_clearing(da_schedule_accepted, da_prices_real, soc_init, max_cycles=3):
    """
    Re-optimisation post-clearing — SIMPLE, PAS DE CasADi.
    
    Logique:
      1. Placer toutes les positions DA acceptées (jamais retirées)
      2. Simuler le SOC forward
      3. Quand une violation est détectée, insérer la correction
         minimale juste AVANT (le plus tard possible)
      4. Max corrections = nombre de DA (1 prep par DA max)
      5. Si pas de slot libre → clipper le SOC
    
    Résultat: plan minimal avec DA + corrections SOC strictement nécessaires.
    Les pas idle restent libres pour le trading intraday.
    """
    N = min(len(da_schedule_accepted), 96)
    soc_init = np.clip(soc_init, SOC_MIN, SOC_MAX)  # Garantir SOC valide
    
    # ── Étape 1: placer les DA ──
    plan = np.zeros(96)        # -1=charge, 0=idle, +1=décharge
    plan_type = np.array(['idle'] * 96)
    
    da_steps = set()
    for t in range(N):
        if da_schedule_accepted[t] < -0.01:
            plan[t] = -1
            plan_type[t] = 'da'
            da_steps.add(t)
        elif da_schedule_accepted[t] > 0.01:
            plan[t] = +1
            plan_type[t] = 'da'
            da_steps.add(t)
    
    if not da_steps:
        return np.zeros(96), np.array(['idle'] * 96), np.full(97, soc_init)
    
    # ── Étape 2: simulation + corrections itératives ──
    # Max corrections = nombre de positions DA (chaque DA a besoin d'au plus 1 prep)
    max_preps = len(da_steps)
    n_preps_added = 0
    max_iterations = max_preps + 5  # Sécurité
    
    for iteration in range(max_iterations):
        # Simuler SOC forward
        soc = np.zeros(97)
        soc[0] = soc_init
        violation_found = False
        
        for t in range(96):
            if plan[t] < -0.01:      # Charge
                soc[t+1] = soc[t] + SOC_STEP
            elif plan[t] > 0.01:     # Décharge
                soc[t+1] = soc[t] - SOC_STEP
            else:
                soc[t+1] = soc[t]
            
            # Vérifier violation
            if soc[t+1] > SOC_MAX + 0.01:
                if n_preps_added >= max_preps:
                    # Plus de budget preps — clipper
                    soc[t+1] = SOC_MAX
                    continue  # Continuer la simulation
                
                corrected = False
                for k in range(t, -1, -1):
                    if plan_type[k] == 'idle' and abs(plan[k]) < 0.01:
                        plan[k] = +1
                        plan_type[k] = 'prep'
                        n_preps_added += 1
                        corrected = True
                        violation_found = True
                        break
                
                if not corrected:
                    soc[t+1] = SOC_MAX
                    continue
                break  # Recommencer la simulation
            
            elif soc[t+1] < SOC_MIN - 0.01:
                if n_preps_added >= max_preps:
                    soc[t+1] = SOC_MIN
                    continue
                
                corrected = False
                for k in range(t, -1, -1):
                    if plan_type[k] == 'idle' and abs(plan[k]) < 0.01:
                        plan[k] = -1
                        plan_type[k] = 'prep'
                        n_preps_added += 1
                        corrected = True
                        violation_found = True
                        break
                
                if not corrected:
                    soc[t+1] = SOC_MIN
                    continue
                break  # Recommencer la simulation
        
        if not violation_found:
            break  # Aucune violation — plan faisable
    
    # ── Étape 3: simulation finale propre ──
    soc = np.zeros(97)
    soc[0] = soc_init
    for t in range(96):
        if plan[t] < -0.01:
            soc[t+1] = min(soc[t] + SOC_STEP, SOC_MAX)
        elif plan[t] > 0.01:
            soc[t+1] = max(soc[t] - SOC_STEP, SOC_MIN)
        else:
            soc[t+1] = soc[t]
    
    n_da = sum(1 for t in range(96) if plan_type[t] == 'da')
    n_prep = sum(1 for t in range(96) if plan_type[t] == 'prep')
    
    return plan, plan_type, soc


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 4 — EXÉCUTION DU PLAN (NOUVEAU)
# ═══════════════════════════════════════════════════════════════════════════════

def execute_plan(full_plan, plan_type, da_prices_real, soc_init):
    """
    Exécute le plan re-optimisé pas à pas sur les prix RÉELS.
    
    Returns:
        plan_profit: profit total du plan (DA + préparation)
        soc_after_plan: profil SOC réel après exécution
        da_profit: profit des positions DA seules
        prep_profit: coût des positions de préparation
        n_da_executed, n_da_failed, n_prep
    """
    N = min(len(full_plan), 96)
    soc = np.clip(soc_init, SOC_MIN, SOC_MAX)  # Garantir SOC valide
    da_profit = 0.0
    prep_profit = 0.0
    n_da_executed = 0
    n_da_failed = 0
    n_prep = 0
    soc_profile = [soc]
    
    for t in range(N):
        price = da_prices_real[min(t, len(da_prices_real) - 1)]
        
        if full_plan[t] < -0.01:  # Charge
            new_soc = soc + SOC_STEP
            if new_soc <= SOC_MAX + 1e-6:
                cost = STEP_MWH / EFF_CHARGE * price
                if plan_type[t] == 'da':
                    da_profit -= cost
                    n_da_executed += 1
                else:
                    prep_profit -= cost
                    n_prep += 1
                soc = new_soc
            else:
                if plan_type[t] == 'da':
                    n_da_failed += 1
        
        elif full_plan[t] > 0.01:  # Décharge
            new_soc = soc - SOC_STEP
            if new_soc >= SOC_MIN - 1e-6:
                revenue = STEP_MWH * EFF_DISCHARGE * price
                if plan_type[t] == 'da':
                    da_profit += revenue
                    n_da_executed += 1
                else:
                    prep_profit += revenue
                    n_prep += 1
                soc = new_soc
            else:
                if plan_type[t] == 'da':
                    n_da_failed += 1
        
        soc_profile.append(soc)
    
    return {
        'da_profit': da_profit,
        'prep_profit': prep_profit,
        'plan_profit': da_profit + prep_profit,
        'soc_after_plan': np.array(soc_profile),
        'soc_final': soc,
        'n_da_executed': n_da_executed,
        'n_da_failed': n_da_failed,
        'n_prep': n_prep,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 5 — MPC INTRADAY PUR PROFIT (NOUVEAU)
# ═══════════════════════════════════════════════════════════════════════════════

def run_intraday_profit(
    full_plan, plan_type, soc_after_plan,
    day_id_prices, da_prices_day,
    forecaster, id_features_df, feature_cols, day_id_indices,
    max_id_cycles=2.0, delta_std=47.0,
):
    """
    MPC intraday = UNIQUEMENT profit + LSTM timing.
    
    Stratégie en 2 couches:
      1. Mean reversion: spread ID-DA > seuil → candidat au trade
      2. LSTM timing: "exécuter maintenant ou attendre un meilleur prix?"
         - Pour un achat: LSTM dit "prix va baisser" → attendre
         - Pour un achat: LSTM dit "prix va monter" → acheter maintenant
         - Pour une vente: inverse
    """
    lookback = forecaster.lookback
    n_steps = len(day_id_prices)
    
    soc_offset = 0.0
    id_profit = 0.0
    id_energy = 0.0
    max_energy = max_id_cycles * CAPACITY_MWH
    
    n_trades = 0
    n_lstm_wait = 0   # Nombre de fois où LSTM dit "attendre"
    n_lstm_go = 0     # Nombre de fois où LSTM dit "exécuter"
    n_correct_dir = 0
    n_dir_checks = 0
    actions_log = []
    
    for i in range(n_steps):
        plan_soc = soc_after_plan[i] if i < len(soc_after_plan) else soc_after_plan[-1]
        real_soc = plan_soc + soc_offset
        
        if i < len(plan_type) and plan_type[i] != 'idle':
            continue
        
        if id_energy >= max_energy:
            continue
        
        global_idx = day_id_indices[i] if i < len(day_id_indices) else -1
        if global_idx < lookback or global_idx < 0:
            continue
        if global_idx > len(id_features_df):
            continue
        
        current_hour = (i * 15 // 60) % 24
        
        in_volatile = (6 <= current_hour <= 9) or (11 <= current_hour <= 14) or (17 <= current_hour <= 20)
        if not in_volatile:
            continue
        
        price_id = day_id_prices[i]
        price_da = da_prices_day[min(i, len(da_prices_day) - 1)]
        spread = price_id - price_da
        
        can_charge = real_soc + SOC_STEP <= SOC_MAX + 1e-6
        can_discharge = real_soc - SOC_STEP >= SOC_MIN - 1e-6
        
        action_mw = 0.0
        action_type = 'idle'
        
        # ── COUCHE 1: Mean reversion — candidat au trade? ──
        candidate = None
        
        if spread < -MEAN_REVERSION_THRESHOLD and can_charge:
            rt_cost = STEP_MWH * abs(price_id) * (1 - ROUND_TRIP_EFF)
            expected_gain = abs(spread) * STEP_MWH
            if expected_gain > rt_cost * 2.5:
                candidate = 'charge'
        
        elif spread > MEAN_REVERSION_THRESHOLD and can_discharge:
            rt_cost = STEP_MWH * abs(price_id) * (1 - ROUND_TRIP_EFF)
            expected_gain = abs(spread) * STEP_MWH
            if expected_gain > rt_cost * 2.5:
                candidate = 'discharge'
        
        if candidate is None:
            continue
        
        # ── COUCHE 2: LSTM timing — exécuter ou attendre? ──
        try:
            features = id_features_df[feature_cols].iloc[
                global_idx - lookback:global_idx
            ].values
            
            if len(features) == lookback:
                predicted_delta = forecaster.predict_delta(features)
                confidence = abs(predicted_delta) / (delta_std + 1e-6)
                
                # Logique timing:
                # - Charge (achat): on veut acheter le plus bas possible
                #   LSTM dit "prix va baisser" (delta < 0) ET confiance haute → attendre
                #   LSTM dit "prix va monter" (delta > 0) → acheter maintenant
                # - Décharge (vente): inverse
                
                if candidate == 'charge' and predicted_delta < 0 and confidence > 0.3:
                    # Prix va encore baisser → attendre un meilleur prix
                    n_lstm_wait += 1
                    continue
                elif candidate == 'discharge' and predicted_delta > 0 and confidence > 0.3:
                    # Prix va encore monter → attendre un meilleur prix
                    n_lstm_wait += 1
                    continue
                else:
                    n_lstm_go += 1
        except Exception:
            n_lstm_go += 1  # En cas d'erreur, exécuter
        
        # ── Exécution ──
        if candidate == 'charge':
            cost = STEP_MWH / EFF_CHARGE * price_id
            id_profit -= cost
            soc_offset += SOC_STEP
            id_energy += STEP_MWH
            n_trades += 1
            action_type = 'meanrev_charge'
            
            future_w = min(i + 4, n_steps)
            if future_w > i + 1:
                if day_id_prices[i+1:future_w].mean() > price_id:
                    n_correct_dir += 1
                n_dir_checks += 1
            
            actions_log.append((i, action_type, real_soc + SOC_STEP, price_id, spread))
        
        elif candidate == 'discharge':
            revenue = STEP_MWH * EFF_DISCHARGE * price_id
            id_profit += revenue
            soc_offset -= SOC_STEP
            id_energy += STEP_MWH
            n_trades += 1
            action_type = 'meanrev_discharge'
            
            future_w = min(i + 4, n_steps)
            if future_w > i + 1:
                if day_id_prices[i+1:future_w].mean() < price_id:
                    n_correct_dir += 1
                n_dir_checks += 1
            
            actions_log.append((i, action_type, real_soc - SOC_STEP, price_id, spread))
    
    dir_acc = n_correct_dir / max(n_dir_checks, 1)
    
    # SOC final = dernier SOC du plan + offset (clippé aux limites)
    final_plan_soc = soc_after_plan[-1] if len(soc_after_plan) > 0 else SOC_INIT
    soc_final = np.clip(final_plan_soc + soc_offset, SOC_MIN, SOC_MAX)
    
    return {
        'id_profit': id_profit,
        'n_trades': n_trades,
        'direction_acc': dir_acc,
        'id_energy': id_energy,
        'actions_log': actions_log,
        'soc_final': soc_final,
        'n_lstm_wait': n_lstm_wait,
        'n_lstm_go': n_lstm_go,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 6 — LSTM Loader (inchangé)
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
              f"{len(self.feature_cols)} features, lookback={self.lookback}")

    def predict_delta(self, features_sequence):
        with torch.no_grad():
            x = torch.FloatTensor(features_sequence).unsqueeze(0).to(self.device)
            return self.model(x).item() * self.delta_std


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 7 — LSTM DA Student-t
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
    model.to(device); model.eval()
    scaler = checkpoint['scaler']
    y_scaler = checkpoint['y_scaler']
    print(f"  [LSTM DA] Student-t: {config['input_size']}→{config['hidden_size']}")
    if 'metrics' in checkpoint:
        m = checkpoint['metrics']
        print(f"  MAE={m['mae']:.1f}, RMSE={m['rmse']:.1f}")
    return {'model': model, 'scaler': scaler, 'y_scaler': y_scaler, 'config': config}


def prepare_da_features(df):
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

    target_start = pd.Timestamp(target_date)
    mask_before = da_features_df['datetime'] < target_start
    input_data = da_features_df[mask_before].tail(96)

    if len(input_data) < 10:
        return np.zeros(96), np.ones(96) * 20.0

    if len(input_data) < 96:
        pad = input_data[da_feature_cols].iloc[[0]].values.repeat(96 - len(input_data), axis=0)
        input_data = np.vstack([pad, input_data[da_feature_cols].values])
    else:
        input_data = input_data[da_feature_cols].values

    X = np.nan_to_num(input_data, nan=0.0)
    X = scaler.transform(X)
    X_t = torch.FloatTensor(X).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        mu, sigma, nu = model(X_t)
    mu = mu.cpu().numpy().flatten()[:96]
    sigma = sigma.cpu().numpy().flatten()[:96]

    mu_real = y_scaler.inverse_transform(mu.reshape(-1, 1)).flatten()
    sigma_real = sigma * y_scaler.scale_[0]

    if len(mu_real) < 96:
        mu_real = np.pad(mu_real, (0, 96 - len(mu_real)), mode='edge')
        sigma_real = np.pad(sigma_real, (0, 96 - len(sigma_real)), mode='edge')
    return mu_real, sigma_real


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE 8 — Features ID (inchangé)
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
    parser = argparse.ArgumentParser(description='MPC v3 — Re-optimisation Post-Clearing')
    parser.add_argument('--da_data', required=True)
    parser.add_argument('--id_data', required=True)
    parser.add_argument('--id_model', required=True)
    parser.add_argument('--da_model', default='../models/lstm_studentt_20260202_163420.pt')
    parser.add_argument('--da_features', default='prices_with_forecasts_ML.csv')
    parser.add_argument('--days', type=int, default=60)
    parser.add_argument('--max_da_cycles', type=float, default=3.0)
    parser.add_argument('--max_id_cycles', type=float, default=2.0)
    args = parser.parse_args()

    print("=" * 70)
    print("  MPC v3 — RE-OPTIMISATION POST-CLEARING")
    print(f"  Batterie: {CAPACITY_KWH}kWh / {MAX_POWER_KW}kW")
    print(f"  SOC: {SOC_MIN:.0%}-{SOC_MAX:.0%} | η={EFF_CHARGE:.0%}/{EFF_DISCHARGE:.0%}")
    print(f"  Mean reversion seuil: {MEAN_REVERSION_THRESHOLD}€")
    print("=" * 70)

    # ─── Chargement ───
    print("\n[1/5] DA data...")
    da_df = pd.read_csv(args.da_data)
    da_df['datetime'] = pd.to_datetime(da_df['datetime'])
    da_df['date'] = da_df['datetime'].dt.date

    print("[2/5] ID data...")
    id_df = pd.read_csv(args.id_data)
    id_df['timestamp'] = pd.to_datetime(id_df['timestamp'])
    if 'price' not in id_df.columns and 'price_intraday' in id_df.columns:
        id_df['price'] = id_df['price_intraday']

    print("[3/5] Features ID...")
    id_features_df, delta_std = prepare_id_features(id_df, da_df)
    print(f"  {len(id_features_df):,} lignes, delta_std={delta_std:.2f}")

    print("[4/5] LSTM ID...")
    forecaster = LSTMForecaster(args.id_model, DEVICE)
    id_feature_cols = forecaster.feature_cols
    missing = [c for c in id_feature_cols if c not in id_features_df.columns]
    if missing:
        print(f"  ⚠️ Missing: {missing}"); return

    print("[5/5] LSTM DA...")
    da_forecaster = load_da_forecaster(args.da_model, DEVICE)
    da_raw_df = pd.read_csv(args.da_features)
    da_features_df, da_feature_cols = prepare_da_features(da_raw_df)
    expected = da_forecaster['config']['input_size']
    if len(da_feature_cols) != expected:
        print(f"  ⚠️ Features mismatch"); return
    print(f"  ✅ {len(da_feature_cols)} features OK")

    # ─── Dates ───
    da_dates = set(da_df['date'].unique())
    id_dates = set(id_features_df['date'].unique())
    da_feat_dates = set(da_features_df['date'].unique())
    common_dates = sorted(da_dates & id_dates & da_feat_dates)
    eval_dates = common_dates[-args.days:]

    print(f"\n  Simulation: {len(eval_dates)} jours ({eval_dates[0]} → {eval_dates[-1]})")
    print(f"\n  {'Date':>12} | {'Plan€':>7} | {'ID€':>7} | {'Tot€':>7} | "
          f"{'DA_ok':>5} | {'Fail':>4} | {'Prep':>4} | {'Trad':>4} | {'SOC':>5}")
    print(f"  {'-'*80}")

    results = []
    soc_carry = SOC_INIT

    for day_i, date in enumerate(eval_dates):
        day_da = da_df[da_df['date'] == date].sort_values('datetime')
        day_id = id_features_df[id_features_df['date'] == date].sort_values('timestamp')
        if len(day_da) < 20 or len(day_id) < 20:
            continue

        da_prices_real = day_da['price'].values
        if len(da_prices_real) < 96:
            da_prices_real = np.pad(da_prices_real, (0, 96 - len(da_prices_real)), mode='edge')
        da_prices_real = da_prices_real[:96]

        # ── ÉTAPE 1: LSTM DA → prix prédits ──
        da_prices_predicted, da_sigma = predict_da_prices(
            da_forecaster, da_features_df, da_feature_cols, date)

        # ── ÉTAPE 2: CasADi DA plan initial ──
        da_schedule_planned, bid_prices = create_da_plan_casadi(
            da_prices_predicted, soc_carry, args.max_da_cycles)

        # ── ÉTAPE 3: Clearing ──
        da_accepted, _, clearing_report = simulate_clearing(
            da_schedule_planned, bid_prices, da_prices_real)

        # ── ÉTAPE 4: RE-OPTIMISATION post-clearing ──
        full_plan, plan_type, soc_planned = reoptimize_post_clearing(
            da_accepted, da_prices_real, soc_carry, args.max_da_cycles)

        # ── ÉTAPE 5: Exécution du plan sur prix réels ──
        plan_result = execute_plan(full_plan, plan_type, da_prices_real, soc_carry)

        # ── ÉTAPE 6: MPC intraday pur profit ──
        day_id_prices = day_id['price'].values
        day_id_indices = day_id.index.values
        da_prices_day = da_prices_real[:len(day_id_prices)]
        if len(da_prices_day) < len(day_id_prices):
            da_prices_day = np.pad(da_prices_day, (0, len(day_id_prices) - len(da_prices_day)), mode='edge')

        id_result = run_intraday_profit(
            full_plan, plan_type, plan_result['soc_after_plan'],
            day_id_prices, da_prices_day,
            forecaster, id_features_df, id_feature_cols, day_id_indices,
            max_id_cycles=args.max_id_cycles,
            delta_std=delta_std,
        )

        # ── SOC carry-over (TOUJOURS dans les limites physiques) ──
        if id_result['n_trades'] > 0:
            soc_carry = id_result['soc_final']
        else:
            soc_carry = plan_result['soc_final']
        soc_carry = np.clip(soc_carry, SOC_MIN, SOC_MAX)

        # ── Résultat jour ──
        total = plan_result['plan_profit'] + id_result['id_profit']
        result = {
            'date': date,
            'da_profit': plan_result['da_profit'],
            'prep_profit': plan_result['prep_profit'],
            'plan_profit': plan_result['plan_profit'],
            'id_profit': id_result['id_profit'],
            'total_profit': total,
            'n_da_executed': plan_result['n_da_executed'],
            'n_da_failed': plan_result['n_da_failed'],
            'n_prep': plan_result['n_prep'],
            'n_trades': id_result['n_trades'],
            'direction_acc': id_result['direction_acc'],
            'n_lstm_wait': id_result['n_lstm_wait'],
            'n_lstm_go': id_result['n_lstm_go'],
            'soc_final': soc_carry,
            'clearing_report': clearing_report,
            'da_sigma_mean': da_sigma.mean(),
        }
        results.append(result)

        if day_i % 5 == 0:
            print(f"  {str(date):>12} | {result['plan_profit']:>+7.1f} | "
                  f"{result['id_profit']:>+7.1f} | {total:>+7.1f} | "
                  f"{result['n_da_executed']:>5} | {result['n_da_failed']:>4} | "
                  f"{result['n_prep']:>4} | {result['n_trades']:>4} | "
                  f"{soc_carry:>4.0%}")

    # ═══════════════════════════════════════════════════════════════════════
    # RÉSULTATS
    # ═══════════════════════════════════════════════════════════════════════
    if not results:
        print("  Aucun résultat!"); return

    res_df = pd.DataFrame(results)
    n = len(res_df)

    plan_avg = res_df['plan_profit'].mean()
    da_avg = res_df['da_profit'].mean()
    prep_avg = res_df['prep_profit'].mean()
    id_avg = res_df['id_profit'].mean()
    total_avg = res_df['total_profit'].mean()
    acceptance_rates = [r['clearing_report']['acceptance_rate'] for r in results]

    print(f"\n{'='*70}")
    print(f"  RÉSULTATS — MPC v3 RE-OPTIMISATION POST-CLEARING")
    print(f"  {CAPACITY_KWH}kWh/{MAX_POWER_KW}kW | SOC {SOC_MIN:.0%}-{SOC_MAX:.0%}")
    print(f"{'='*70}")
    print(f"  ─── PLAN (DA + préparation) ───")
    print(f"  Taux acceptance DA  : {np.mean(acceptance_rates):.1%}")
    print(f"  DA profit (pur)     : {da_avg:+.2f} €/jour ({da_avg*365:+,.0f} €/an)")
    print(f"  Préparation SOC     : {prep_avg:+.2f} €/jour (coût des ajustements)")
    print(f"  Plan total          : {plan_avg:+.2f} €/jour ({plan_avg*365:+,.0f} €/an)")
    print(f"  DA failed           : {res_df['n_da_failed'].mean():.1f}/jour")
    print(f"  Prep trades/jour    : {res_df['n_prep'].mean():.1f}")
    print(f"  ─── INTRADAY (pur profit) ───")
    print(f"  ID profit           : {id_avg:+.2f} €/jour ({id_avg*365:+,.0f} €/an)")
    print(f"  Trades/jour         : {res_df['n_trades'].mean():.1f}")
    print(f"  Direction accuracy  : {res_df['direction_acc'].mean():.1%}")
    total_wait = res_df['n_lstm_wait'].sum()
    total_go = res_df['n_lstm_go'].sum()
    print(f"  LSTM timing        : {total_go} exec / {total_wait} wait "
          f"({total_wait/(total_go+total_wait+1e-6):.0%} filtrés)")
    print(f"  ─── TOTAL ───")
    print(f"  TOTAL               : {total_avg:+.2f} €/jour ({total_avg*365:+,.0f} €/an)")
    total_pos = (res_df['total_profit'] > 0).sum()
    print(f"  Jours positifs      : {total_pos}/{n}")
    print(f"{'='*70}")

    # ─── Plot ───
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f'MPC v3 Re-Optimisation ({CAPACITY_KWH}kWh/{MAX_POWER_KW}kW)\n'
                 f'Plan: {plan_avg:+.1f}€/j | ID: {id_avg:+.1f}€/j | Total: {total_avg:+.1f}€/j',
                 fontsize=13, fontweight='bold')

    ax = axes[0, 0]
    ax.bar(range(n), res_df['da_profit'], alpha=0.6, label='DA', color='steelblue')
    ax.bar(range(n), res_df['prep_profit'], alpha=0.6, label='Prep', color='#ef5350',
           bottom=res_df['da_profit'])
    ax.bar(range(n), res_df['id_profit'], alpha=0.6, label='ID', color='orange',
           bottom=res_df['da_profit'] + res_df['prep_profit'])
    ax.axhline(total_avg, color='red', linewidth=2, linestyle='--', label=f'Total={total_avg:+.1f}€')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_title('PnL / jour'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(np.cumsum(res_df['total_profit']), 'b-', linewidth=2, label='Total')
    ax.plot(np.cumsum(res_df['plan_profit']), 'g--', alpha=0.5, label='Plan seul')
    ax.plot(np.cumsum(res_df['id_profit']), 'r--', alpha=0.5, label='ID seul')
    ax.set_title('PnL cumulé'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    ax.bar(range(n), res_df['n_da_executed'], alpha=0.7, label='DA exécuté', color='steelblue')
    ax.bar(range(n), res_df['n_prep'], alpha=0.7, label='Préparation', color='#ef5350',
           bottom=res_df['n_da_executed'])
    ax.bar(range(n), res_df['n_trades'], alpha=0.7, label='ID trades', color='orange',
           bottom=res_df['n_da_executed'] + res_df['n_prep'])
    ax.set_title('Actions / jour'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.hist(acceptance_rates, bins=20, color='#42a5f5', alpha=0.7, edgecolor='white')
    ax.axvline(np.mean(acceptance_rates), color='red', linewidth=2,
               label=f'Moy: {np.mean(acceptance_rates):.0%}')
    ax.set_title('Taux acceptance DA'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    soc_finals = res_df['soc_final'].values
    ax.plot(soc_finals, 'b-', linewidth=1.5, label='SOC fin de jour')
    ax.axhline(SOC_MIN, color='red', linestyle='--', alpha=0.5)
    ax.axhline(SOC_MAX, color='red', linestyle='--', alpha=0.5)
    ax.axhline(0.5, color='gray', linestyle=':', alpha=0.3)
    ax.set_title('SOC carry-over'); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    ax.scatter(res_df['plan_profit'], res_df['id_profit'], alpha=0.5, c='steelblue', s=50)
    ax.axhline(0, color='gray', linewidth=0.5); ax.axvline(0, color='gray', linewidth=0.5)
    ax.set_xlabel('Plan profit (€)'); ax.set_ylabel('ID profit (€)')
    ax.set_title('Plan vs ID profit'); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('mpc_v3_reoptimize_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [PLOT] mpc_v3_reoptimize_results.png")


if __name__ == '__main__':
    main()