"""
=============================================================================
 da_id_realistic.py
 
 Pipeline RÉALISTE: DA clearing + Intraday sur heures rejetées
 
 Flux marché réel:
   1. Optimizer DA → schedule complet (96 pas)
   2. Clearing price fixé par le marché
   3. Certains bids acceptés (contrat obligatoire au clearing price)
   4. Certains bids rejetés (heures libres)
   5. Heures libres → trade intraday (rule-based sur spread ID-DA)
   6. CONTRAINTE: SOC doit être au bon niveau avant chaque heure DA acceptée
 
 Acceptation bid:
   - On VEND (décharge): accepté si prix_DA_bid ≤ clearing_price
     → on est moins cher que le marché, on est dispatché
   - On ACHÈTE (charge): accepté si prix_DA_bid ≥ clearing_price  
     → on est prêt à payer plus, on est dispatché
   - RIEN (power ≈ 0): pas de bid → heure libre
 
 Usage:
   python da_id_realistic.py --da_data prices_with_forecasts_ML.csv \
                             --id_data intraday_dynamics.csv \
                             --days 60 --spread_threshold 8.0
=============================================================================
"""

import numpy as np
import pandas as pd
import casadi as ca
import matplotlib.pyplot as plt
import argparse

# ─────────────────────────────────────────────────────────────────────────────
BATTERY_CAPACITY = 900
MAX_POWER = 900
EFFICIENCY = 0.94
SOC_MIN = 0.20
SOC_MAX = 0.80
SOC_INIT = 0.50
DT = 0.25  # 15 min
USABLE_CAPACITY = BATTERY_CAPACITY * (SOC_MAX - SOC_MIN)  # 540 kWh
ETA_CH = np.sqrt(EFFICIENCY)
ETA_DIS = np.sqrt(EFFICIENCY)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. DA OPTIMIZER
# ═══════════════════════════════════════════════════════════════════════════════

class DayAheadOptimizer:
    def __init__(self):
        self.solver_opts = {
            'ipopt.print_level': 0, 'print_time': False,
            'ipopt.max_iter': 1000, 'ipopt.tol': 1e-6,
        }
    
    def optimize(self, predicted_prices, soc_init=SOC_INIT, max_cycles=1.5):
        """Optimise le schedule DA basé sur les prix PRÉDITS."""
        N = len(predicted_prices)
        prices = np.array(predicted_prices, dtype=float)
        opti = ca.Opti()
        
        P_ch = opti.variable(N)
        P_dis = opti.variable(N)
        soc = opti.variable(N + 1)
        
        revenue = 0
        for t in range(N):
            revenue += prices[t] * (P_dis[t] - P_ch[t]) * DT / 1000.0
        opti.minimize(-revenue)
        
        if max_cycles is not None:
            max_tp = max_cycles * 2 * USABLE_CAPACITY
            tp = 0
            for t in range(N):
                tp += (P_ch[t] + P_dis[t]) * DT
            opti.subject_to(tp <= max_tp)
        
        opti.subject_to(soc[0] == soc_init)
        for t in range(N):
            delta = (P_ch[t] * ETA_CH - P_dis[t] / ETA_DIS) * DT / BATTERY_CAPACITY
            opti.subject_to(soc[t+1] == soc[t] + delta)
            opti.subject_to(P_ch[t] >= 0)
            opti.subject_to(P_ch[t] <= MAX_POWER)
            opti.subject_to(P_dis[t] >= 0)
            opti.subject_to(P_dis[t] <= MAX_POWER)
            opti.subject_to(soc[t+1] >= SOC_MIN)
            opti.subject_to(soc[t+1] <= SOC_MAX)
        
        opti.solver('ipopt', self.solver_opts)
        
        try:
            sol = opti.solve()
            P_ch_val = np.array(sol.value(P_ch)).flatten()
            P_dis_val = np.array(sol.value(P_dis)).flatten()
            soc_val = np.array(sol.value(soc)).flatten()
            power = P_dis_val - P_ch_val
            throughput = np.sum((P_ch_val + P_dis_val) * DT)
            cycles = throughput / (2 * USABLE_CAPACITY)
            return {
                'power': power, 'soc': soc_val, 'cycles': cycles,
                'P_ch': P_ch_val, 'P_dis': P_dis_val, 'status': 'Optimal',
            }
        except:
            return {
                'power': np.zeros(N), 'soc': np.ones(N+1)*soc_init,
                'cycles': 0.0, 'P_ch': np.zeros(N), 'P_dis': np.zeros(N),
                'status': 'Failed',
            }


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CLEARING PRICE SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_clearing(da_schedule, predicted_prices, clearing_prices):
    """
    Simule l'acceptation/rejet des bids DA par le marché.
    
    On suppose que notre bid price = prix prédit par le LSTM.
    Le clearing price est le vrai prix DA du marché.
    
    Logique:
      - Si on VEND (power > 0, décharge):
        Accepté si notre bid ≤ clearing (on est compétitif)
        En pratique: le LSTM a prédit un pic → on bid → si le clearing
        confirme le pic, on est accepté
        
      - Si on ACHÈTE (power < 0, charge):
        Accepté si notre bid ≥ clearing (on veut acheter)
        En pratique: le LSTM a prédit un creux → on bid → si le clearing
        confirme le creux, on est accepté
        
      - Si power ≈ 0: pas de bid → heure libre
    
    Returns:
      accepted: bool array (96,) — True si le bid est accepté
      da_profit: profit garanti des heures acceptées (au clearing price)
    """
    N = len(da_schedule)
    accepted = np.zeros(N, dtype=bool)
    da_profit = 0.0
    IDLE_THRESHOLD = 10.0
    
    for t in range(N):
        power = da_schedule[t]
        
        if abs(power) < IDLE_THRESHOLD:
            # Pas de bid → heure libre
            accepted[t] = False
            continue
        
        if power > 0:
            # VENTE (décharge): accepté si on est compétitif
            # Notre bid = prix prédit. Accepté si bid ≤ clearing
            # Plus simplement: accepté si le clearing confirme que c'est un bon moment
            # On utilise: accepté si clearing_price >= prix_prédit * 0.8
            # (marge de tolérance car le clearing peut être un peu différent)
            if clearing_prices[t] >= predicted_prices[t] * 0.7:
                accepted[t] = True
                # Profit au clearing price (pas au prix prédit!)
                da_profit += power * clearing_prices[t] * DT / 1000.0
            else:
                accepted[t] = False
        
        else:
            # ACHAT (charge): accepté si clearing est bas
            # Accepté si clearing_price <= prix_prédit * 1.3
            if clearing_prices[t] <= predicted_prices[t] * 1.3:
                accepted[t] = True
                # Profit (négatif car on achète)
                da_profit += power * clearing_prices[t] * DT / 1000.0
            else:
                accepted[t] = False
    
    return accepted, da_profit


# ═══════════════════════════════════════════════════════════════════════════════
# 3. INTRADAY OPTIMIZER (heures libres avec contrainte SOC)
# ═══════════════════════════════════════════════════════════════════════════════

class IntradayOptimizer:
    """
    Optimise le trading intraday sur les heures libres.
    
    Contrainte clé: le SOC doit être au bon niveau AVANT chaque
    heure DA acceptée.
    """
    
    def __init__(self, spread_threshold=5.0, max_power_frac=0.5):
        self.spread_threshold = spread_threshold
        self.max_id_power = MAX_POWER * max_power_frac
        self.solver_opts = {
            'ipopt.print_level': 0, 'print_time': False,
            'ipopt.max_iter': 500, 'ipopt.tol': 1e-5,
        }
    
    def optimize_free_window(self, id_prices, soc_start, soc_end_target,
                              cycle_budget_kwh):
        """
        Optimise une fenêtre d'heures libres consécutives.
        
        Contrainte: SOC final = soc_end_target (prêt pour le prochain DA)
        
        Args:
            id_prices: prix intraday pour chaque pas de la fenêtre
            soc_start: SOC au début de la fenêtre
            soc_end_target: SOC requis à la fin (pour le prochain DA)
            cycle_budget_kwh: budget énergie restant pour l'ID
        
        Returns:
            powers: array de puissance pour chaque pas (>0 décharge, <0 charge)
        """
        N = len(id_prices)
        if N == 0:
            return np.array([])
        
        prices = np.array(id_prices, dtype=float)
        opti = ca.Opti()
        
        P_ch = opti.variable(N)
        P_dis = opti.variable(N)
        soc = opti.variable(N + 1)
        
        # Objectif: maximiser profit intraday
        revenue = 0
        for t in range(N):
            revenue += prices[t] * (P_dis[t] - P_ch[t]) * DT / 1000.0
        opti.minimize(-revenue)
        
        # SOC initial et final
        opti.subject_to(soc[0] == soc_start)
        opti.subject_to(soc[N] == soc_end_target)  # ← contrainte clé!
        
        # Contraintes classiques
        for t in range(N):
            delta = (P_ch[t] * ETA_CH - P_dis[t] / ETA_DIS) * DT / BATTERY_CAPACITY
            opti.subject_to(soc[t+1] == soc[t] + delta)
            opti.subject_to(P_ch[t] >= 0)
            opti.subject_to(P_ch[t] <= self.max_id_power)
            opti.subject_to(P_dis[t] >= 0)
            opti.subject_to(P_dis[t] <= self.max_id_power)
            opti.subject_to(soc[t+1] >= SOC_MIN)
            opti.subject_to(soc[t+1] <= SOC_MAX)
        
        # Budget cycles
        tp = 0
        for t in range(N):
            tp += (P_ch[t] + P_dis[t]) * DT
        opti.subject_to(tp <= cycle_budget_kwh)
        
        opti.solver('ipopt', self.solver_opts)
        
        try:
            sol = opti.solve()
            P_ch_val = np.array(sol.value(P_ch)).flatten()
            P_dis_val = np.array(sol.value(P_dis)).flatten()
            return P_dis_val - P_ch_val
        except:
            # Échec → ne rien faire
            return np.zeros(N)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. SIMULATION JOURNÉE COMPLÈTE
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_day(da_schedule, predicted_prices, clearing_prices, id_prices,
                 da_soc_trajectory, id_optimizer, max_cycles_total, da_cycles):
    """
    Simule une journée réaliste:
      1. Clearing → heures acceptées/rejetées
      2. Heures acceptées → exécuter DA au clearing price
      3. Fenêtres libres → optimiser intraday avec contrainte SOC
    """
    
    # ─── Étape 1: Clearing ───
    accepted, _ = simulate_clearing(da_schedule, predicted_prices, clearing_prices)
    n_accepted = accepted.sum()
    n_rejected = (~accepted).sum()
    
    # ─── Étape 2: Identifier les fenêtres libres ───
    # Une fenêtre = suite de pas consécutifs NON acceptés
    windows = []  # [(start, end, soc_start_target, soc_end_target), ...]
    
    t = 0
    while t < 96:
        if not accepted[t]:
            # Début d'une fenêtre libre
            win_start = t
            while t < 96 and not accepted[t]:
                t += 1
            win_end = t  # exclusif
            
            # SOC cible au début = SOC du plan DA à ce moment
            soc_start_target = da_soc_trajectory[win_start]
            
            # SOC cible à la fin = SOC que le DA attend au prochain pas accepté
            if win_end < 96:
                soc_end_target = da_soc_trajectory[win_end]
            else:
                # Fin de journée → retour au SOC initial
                soc_end_target = SOC_INIT
            
            windows.append((win_start, win_end, soc_start_target, soc_end_target))
        else:
            t += 1
    
    # ─── Étape 3: Optimiser chaque fenêtre libre ───
    id_budget = (max_cycles_total - da_cycles) * 2 * USABLE_CAPACITY
    id_throughput = 0.0
    
    id_power_schedule = np.zeros(96)
    
    for (ws, we, soc_s, soc_e) in windows:
        window_prices = id_prices[ws:we]
        remaining_budget = max(0, id_budget - id_throughput)
        
        if remaining_budget <= 0 or len(window_prices) == 0:
            continue
        
        # Vérifier s'il y a assez de spread dans la fenêtre
        if window_prices.max() - window_prices.min() < id_optimizer.spread_threshold:
            continue
        
        powers = id_optimizer.optimize_free_window(
            id_prices=window_prices,
            soc_start=soc_s,
            soc_end_target=soc_e,
            cycle_budget_kwh=remaining_budget,
        )
        
        id_power_schedule[ws:we] = powers
        id_throughput += np.sum(np.abs(powers)) * DT
    
    # ─── Étape 4: Calculer les profits ───
    soc = SOC_INIT
    da_profit = 0.0
    id_profit = 0.0
    total_profit = 0.0
    history = []
    
    for t in range(96):
        if accepted[t]:
            # ─── Heure DA acceptée: exécuter au clearing price ───
            power = da_schedule[t]  # >0 décharge, <0 charge
            
            # Update SOC
            if power > 0:  # décharge
                delta_soc = -power / ETA_DIS * DT / BATTERY_CAPACITY
            else:  # charge
                delta_soc = -power * ETA_CH * DT / BATTERY_CAPACITY
            
            soc = np.clip(soc + delta_soc, SOC_MIN, SOC_MAX)
            
            # Profit au CLEARING price (garanti par contrat)
            revenue = power * clearing_prices[t] * DT / 1000.0
            da_profit += revenue
            total_profit += revenue
            
            history.append({
                'timestep': t, 'hour': t * 0.25,
                'price_da': clearing_prices[t], 'price_id': id_prices[t],
                'power': power, 'soc': soc, 'revenue': revenue,
                'mode': 'DA_ACCEPTED',
            })
        
        else:
            # ─── Heure libre: exécuter le trade intraday ───
            power = id_power_schedule[t]  # >0 décharge, <0 charge
            
            if power > 0:  # décharge
                delta_soc = -power / ETA_DIS * DT / BATTERY_CAPACITY
            else:  # charge
                delta_soc = -power * ETA_CH * DT / BATTERY_CAPACITY
            
            soc = np.clip(soc + delta_soc, SOC_MIN, SOC_MAX)
            
            # Profit au prix INTRADAY
            revenue = power * id_prices[t] * DT / 1000.0
            id_profit += revenue
            total_profit += revenue
            
            mode = 'ID_TRADE' if abs(power) > 1 else 'ID_IDLE'
            history.append({
                'timestep': t, 'hour': t * 0.25,
                'price_da': clearing_prices[t], 'price_id': id_prices[t],
                'power': power, 'soc': soc, 'revenue': revenue,
                'mode': mode,
            })
    
    id_cycles = id_throughput / (2 * USABLE_CAPACITY)
    
    return {
        'da_profit': da_profit,
        'id_profit': id_profit,
        'total_profit': total_profit,
        'da_cycles': da_cycles,
        'id_cycles': id_cycles,
        'total_cycles': da_cycles + id_cycles,
        'n_accepted': int(n_accepted),
        'n_rejected': int(n_rejected),
        'n_windows': len(windows),
        'id_trades': int(np.sum(np.abs(id_power_schedule) > 1)),
        'history': history,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5. MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='DA Clearing + Intraday Réaliste')
    parser.add_argument('--da_data', type=str, required=True)
    parser.add_argument('--id_data', type=str, required=True)
    parser.add_argument('--days', type=int, default=30)
    parser.add_argument('--max_cycles_total', type=float, default=5.0)
    parser.add_argument('--da_max_cycles', type=float, default=1.5)
    parser.add_argument('--spread_threshold', type=float, default=8.0,
                        help='Spread min dans fenêtre pour trader ID')
    parser.add_argument('--max_power_frac', type=float, default=0.5)
    args = parser.parse_args()
    
    print("=" * 70)
    print("  DA CLEARING + INTRADAY RÉALISTE")
    print("  1) DA schedule → clearing → accepté/rejeté")
    print("  2) Heures rejetées → intraday avec contrainte SOC")
    print(f"  Cycles: {args.max_cycles_total}/jour | Spread seuil: {args.spread_threshold}€")
    print("=" * 70)
    
    # 1. Données DA
    print(f"\n[1/3] Données...")
    da_df = pd.read_csv(args.da_data)
    da_df['datetime'] = pd.to_datetime(da_df['datetime'])
    da_df['date'] = da_df['datetime'].dt.date
    print(f"  DA: {len(da_df):,} lignes")
    
    id_df = pd.read_csv(args.id_data)
    id_df['timestamp'] = pd.to_datetime(id_df['timestamp'])
    id_df['date'] = id_df['timestamp'].dt.date
    print(f"  ID: {len(id_df):,} lignes")
    
    # 2. Setup
    print(f"\n[2/3] Setup...")
    da_optimizer = DayAheadOptimizer()
    id_optimizer = IntradayOptimizer(
        spread_threshold=args.spread_threshold,
        max_power_frac=args.max_power_frac,
    )
    
    # Jours communs
    da_days = set(da_df.groupby('date').filter(lambda g: len(g) == 96)['date'].unique())
    id_days = set(id_df.groupby('date').filter(lambda g: len(g) >= 96)['date'].unique())
    common_days = sorted(da_days & id_days)
    eval_days = common_days[-args.days:]
    print(f"  Jours communs: {len(common_days)} | Évaluation: {len(eval_days)}")
    
    # 3. Simulation
    print(f"\n[3/3] Simulation...")
    print(f"  {'Date':>12} | {'DA€':>7} | {'ID€':>7} | {'Total€':>7} | "
          f"{'Acc':>3} | {'Rej':>3} | {'Win':>3} | {'Trd':>3} | "
          f"{'CycDA':>5} | {'CycID':>5}")
    print(f"  {'-'*85}")
    
    results = []
    
    for i, day in enumerate(eval_days):
        # Prix DA
        day_da = da_df[da_df['date'] == day].sort_values('datetime')
        if len(day_da) != 96:
            continue
        da_prices = day_da['price'].values  # vrai clearing prices
        
        # Prix ID
        day_id = id_df[id_df['date'] == day].sort_values('timestamp')
        if len(day_id) < 96:
            continue
        day_id = day_id.iloc[:96]
        id_prices = day_id['price'].values
        
        # ─── Simulation des prix prédits ───
        # En vrai, le LSTM prédirait les prix DA. Ici on simule avec du bruit
        # pour être réaliste (le LSTM n'est pas parfait)
        noise = np.random.normal(0, da_prices.std() * 0.15, 96)
        predicted_prices = da_prices + noise
        
        # DA optimizer (utilise les prix PRÉDITS)
        da_result = da_optimizer.optimize(
            predicted_prices, soc_init=SOC_INIT, max_cycles=args.da_max_cycles)
        
        if da_result['status'] != 'Optimal':
            continue
        
        da_schedule = da_result['power']
        da_soc = da_result['soc']
        da_cycles = da_result['cycles']
        
        # Simuler la journée
        day_result = simulate_day(
            da_schedule=da_schedule,
            predicted_prices=predicted_prices,
            clearing_prices=da_prices,
            id_prices=id_prices,
            da_soc_trajectory=da_soc,
            id_optimizer=id_optimizer,
            max_cycles_total=args.max_cycles_total,
            da_cycles=da_cycles,
        )
        day_result['date'] = str(day)
        results.append(day_result)
        
        if (i + 1) % 5 == 1 or i < 3:
            r = day_result
            print(f"  {day} | {r['da_profit']:+7.1f} | {r['id_profit']:+7.1f} | "
                  f"{r['total_profit']:+7.1f} | "
                  f"{r['n_accepted']:3d} | {r['n_rejected']:3d} | "
                  f"{r['n_windows']:3d} | {r['id_trades']:3d} | "
                  f"{r['da_cycles']:5.2f} | {r['id_cycles']:5.2f}")
    
    if not results:
        print("  Aucun résultat!")
        return
    
    # ─── Résumé ───
    da_p = [r['da_profit'] for r in results]
    id_p = [r['id_profit'] for r in results]
    tot_p = [r['total_profit'] for r in results]
    
    print(f"\n{'='*70}")
    print(f"  RÉSULTATS — DA CLEARING + INTRADAY")
    print(f"{'='*70}")
    print(f"  Jours              : {len(results)}")
    print(f"  ─── PROFIT ───")
    print(f"  DA (clearing)      : {np.mean(da_p):+.2f} €/jour "
          f"(total: {np.sum(da_p):+.0f}€)")
    print(f"  Intraday           : {np.mean(id_p):+.2f} €/jour "
          f"(total: {np.sum(id_p):+.0f}€)")
    print(f"  TOTAL              : {np.mean(tot_p):+.2f} €/jour "
          f"(total: {np.sum(tot_p):+.0f}€)")
    print(f"  ID contribution    : {np.mean(id_p)/max(0.01,np.mean(tot_p))*100:+.1f}%")
    print(f"  Jours ID > 0       : {sum(1 for p in id_p if p > 0)}/{len(results)}")
    print(f"  ─── MARCHÉ DA ───")
    print(f"  Bids acceptés/jour : {np.mean([r['n_accepted'] for r in results]):.0f}/96")
    print(f"  Bids rejetés/jour  : {np.mean([r['n_rejected'] for r in results]):.0f}/96")
    print(f"  Fenêtres libres    : {np.mean([r['n_windows'] for r in results]):.1f}/jour")
    print(f"  ─── CYCLES ───")
    print(f"  DA cycles          : {np.mean([r['da_cycles'] for r in results]):.2f}")
    print(f"  ID cycles          : {np.mean([r['id_cycles'] for r in results]):.2f}")
    print(f"  Total              : {np.mean([r['total_cycles'] for r in results]):.2f}")
    print(f"  ─── TRADES ───")
    print(f"  Trades ID/jour     : {np.mean([r['id_trades'] for r in results]):.0f}")
    
    # Annualisé
    annual_da = np.mean(da_p) * 365
    annual_id = np.mean(id_p) * 365
    annual_tot = np.mean(tot_p) * 365
    print(f"  ─── ANNUALISÉ ───")
    print(f"  DA                 : {annual_da:+,.0f} €/an")
    print(f"  Intraday           : {annual_id:+,.0f} €/an")
    print(f"  TOTAL              : {annual_tot:+,.0f} €/an")
    
    # ─── Plot ───
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle(f'DA Clearing + Intraday — '
                 f'DA: {np.mean(da_p):+.1f}€ + '
                 f'ID: {np.mean(id_p):+.1f}€ = '
                 f'{np.mean(tot_p):+.1f}€/jour',
                 fontsize=13, fontweight='bold')
    
    x = np.arange(len(results))
    
    # Stacked profit
    ax = axes[0, 0]
    ax.bar(x, da_p, label='DA', color='#2962ff', alpha=0.7)
    ax.bar(x, id_p, bottom=da_p, label='ID', color='#26a69a', alpha=0.7)
    ax.axhline(0, color='gray', lw=0.5)
    ax.set_ylabel('€'); ax.set_title('Profit/jour (DA + ID)')
    ax.legend(); ax.grid(True, alpha=0.3)
    
    # ID seul
    ax = axes[0, 1]
    colors = ['#26a69a' if p > 0 else '#ef5350' for p in id_p]
    ax.bar(x, id_p, color=colors, alpha=0.7)
    ax.axhline(0, color='black', lw=0.5)
    ax.set_ylabel('€'); ax.set_title('Profit Intraday seul')
    ax.grid(True, alpha=0.3)
    
    # Cumulé
    ax = axes[0, 2]
    ax.plot(np.cumsum(da_p), 'b-', lw=2, label=f'DA ({np.sum(da_p):+,.0f}€)')
    ax.plot(np.cumsum(id_p), 'g-', lw=2, label=f'ID ({np.sum(id_p):+,.0f}€)')
    ax.plot(np.cumsum(tot_p), 'k-', lw=2.5, label=f'Total ({np.sum(tot_p):+,.0f}€)')
    ax.set_ylabel('€ cumulé'); ax.set_title('Cumulé')
    ax.legend(); ax.grid(True, alpha=0.3)
    
    # Acceptance rate
    ax = axes[1, 0]
    acc = [r['n_accepted'] for r in results]
    rej = [r['n_rejected'] for r in results]
    ax.bar(x, acc, label='Acceptés', color='#2962ff', alpha=0.7)
    ax.bar(x, rej, bottom=acc, label='Rejetés', color='#ff6d00', alpha=0.7)
    ax.set_ylabel('Pas/96'); ax.set_title('Bids DA: Acceptés vs Rejetés')
    ax.legend(); ax.grid(True, alpha=0.3)
    
    # Scatter: nb trades → profit ID
    ax = axes[1, 1]
    trades = [r['id_trades'] for r in results]
    ax.scatter(trades, id_p, c='#42a5f5', alpha=0.6, s=40)
    ax.axhline(0, color='gray', lw=0.5)
    ax.set_xlabel('Trades ID'); ax.set_ylabel('Profit ID (€)')
    ax.set_title('Trades → Profit'); ax.grid(True, alpha=0.3)
    
    # Détail meilleur jour
    best_idx = max(range(len(results)), key=lambda i: results[i]['total_profit'])
    r = results[best_idx]
    hist = pd.DataFrame(r['history'])
    
    ax = axes[1, 2]
    hours = hist['timestep'] * 0.25
    ax.plot(hours, hist['price_da'], 'b-', lw=1.5, label='Prix DA')
    ax.plot(hours, hist['price_id'], 'r-', lw=1, alpha=0.5, label='Prix ID')
    
    # Colorer par mode
    for mode, color, alpha in [('DA_ACCEPTED', 'blue', 0.1),
                                ('ID_TRADE', 'green', 0.15),
                                ('ID_IDLE', 'gray', 0.05)]:
        mask = hist['mode'] == mode
        if mask.any():
            ax.fill_between(hours, hist['price_da'].min()-5,
                           hist['price_da'].max()+5,
                           where=mask, alpha=alpha, color=color, label=mode)
    
    ax.set_xlabel('Heures'); ax.set_ylabel('€/MWh')
    ax.set_title(f'Jour: {r["date"]} (DA:{r["da_profit"]:+.0f} + ID:{r["id_profit"]:+.0f}€)')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('da_id_realistic_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  [PLOT] da_id_realistic_results.png")
    
    print(f"\n{'='*70}")
    print(f"  ✅ PIPELINE DA + INTRADAY RÉALISTE COMPLET")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()