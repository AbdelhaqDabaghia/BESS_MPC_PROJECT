#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
BATTERY OPTIMIZER - PAPER FORMULATION (MILP)
═══════════════════════════════════════════════════════════════════════════════

Implémentation EXACTE de la formulation du paper:

Eq (1): SoC_{i+1} = SoC_i + η+·c_i·Δt - d_i·Δt/η-     [Dynamique SOC]
Eq (2): 0 ≤ c_i, d_i ≤ P_max                          [Limites puissance]
Eq (3): c_i·(1-b_i) = 0, d_i·b_i = 0, b_i ∈ {0,1}    [Anti-simultané BINAIRE]
Eq (4): Σ c_i·Δt ≤ N_cycles_max × SoC_capacity       [Limite cycles]
Eq (5): SoC_N = SoC_0                                 [SOC cyclique]
Eq (6): max Δt × Σ (p_bid·d_i - p_ask·c_i)           [Objectif]

Solveur: MILP (CBC/GLPK/Gurobi)
═══════════════════════════════════════════════════════════════════════════════
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, List
from datetime import datetime
import json
import os

# MILP Solver - Using PuLP (gratuit, inclut CBC)
try:
    import pulp
    SOLVER_AVAILABLE = True
except ImportError:
    print("[ERROR] PuLP not installed. Run: pip install pulp")
    SOLVER_AVAILABLE = False


# ════════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════

@dataclass
class BatteryConfig:
    """Configuration batterie selon le paper"""
    
    # Capacité et puissance
    capacity_mwh: float = 0.9           # SoC_max [MWh] (900 kWh)
    max_power_mw: float = 0.9           # P_bar [MW] (900 kW)
    
    # Efficacités asymétriques
    eta_charge: float = 0.97            # η+ efficacité charge
    eta_discharge: float = 0.97         # η- efficacité décharge
    
    # Limites SOC
    soc_min: float = 0.2                # 20%
    soc_max: float = 0.8                # 80%
    
    # Cycles
    max_cycles_per_day: float = 3.0     # N_cycles_max
    
    # Temps
    delta_t: float = 0.25               # Δt = 15 min = 0.25 h
    timesteps_per_day: int = 96         # 24h / 15min
    
    # SOC initial
    initial_soc: float = 0.5            # 50%
    
    @property
    def usable_capacity_mwh(self) -> float:
        """Capacité utilisable entre SOC_min et SOC_max"""
        return self.capacity_mwh * (self.soc_max - self.soc_min)
    
    @property
    def round_trip_efficiency(self) -> float:
        """Efficacité aller-retour η+ × η-"""
        return self.eta_charge * self.eta_discharge


DEFAULT_CONFIG = BatteryConfig()


# ════════════════════════════════════════════════════════════════════════════════
# MILP OPTIMIZER (FORMULATION PAPER)
# ════════════════════════════════════════════════════════════════════════════════

def optimize_milp_paper(
    prices: np.ndarray,
    soc_init: float = 0.5,
    config: BatteryConfig = DEFAULT_CONFIG,
    prices_ask: Optional[np.ndarray] = None,
    prices_bid: Optional[np.ndarray] = None,
    enforce_cyclic_soc: bool = True,
    verbose: bool = False
) -> Dict:
    """
    Optimisation MILP selon la formulation exacte du paper.
    
    Args:
        prices: Prix €/MWh (utilisé si prices_ask/bid non fournis)
        soc_init: SOC initial (fraction 0-1)
        config: Configuration batterie
        prices_ask: Prix d'achat (optionnel)
        prices_bid: Prix de vente (optionnel)
        enforce_cyclic_soc: Si True, SOC_final = SOC_initial (Eq.5)
        verbose: Afficher détails
        
    Returns:
        Dict avec power, soc, revenue, etc.
    """
    
    if not SOLVER_AVAILABLE:
        raise ImportError("PuLP not available. Install with: pip install pulp")
    
    n = len(prices)
    dt = config.delta_t
    
    # Prix bid/ask (si non fournis, utiliser le même prix)
    if prices_ask is None:
        prices_ask = prices
    if prices_bid is None:
        prices_bid = prices
    
    # Conversion en MW
    P_max = config.max_power_mw
    SoC_cap = config.capacity_mwh
    SoC_min_abs = config.soc_min * SoC_cap  # MWh
    SoC_max_abs = config.soc_max * SoC_cap  # MWh
    SoC_init_abs = soc_init * SoC_cap       # MWh
    
    eta_plus = config.eta_charge
    eta_minus = config.eta_discharge
    
    # ─────────────────────────────────────────────────────────────────────────
    # CRÉER LE PROBLÈME MILP
    # ─────────────────────────────────────────────────────────────────────────
    
    prob = pulp.LpProblem("BESS_Optimization", pulp.LpMaximize)
    
    # ─────────────────────────────────────────────────────────────────────────
    # VARIABLES DE DÉCISION
    # ─────────────────────────────────────────────────────────────────────────
    
    # c_i : Puissance de charge [MW] (Eq.2)
    c = [pulp.LpVariable(f"c_{i}", lowBound=0, upBound=P_max) for i in range(n)]
    
    # d_i : Puissance de décharge [MW] (Eq.2)
    d = [pulp.LpVariable(f"d_{i}", lowBound=0, upBound=P_max) for i in range(n)]
    
    # b_i : Variable binaire (Eq.3)
    # b_i = 1 → décharge autorisée, charge interdite
    # b_i = 0 → charge autorisée, décharge interdite
    b = [pulp.LpVariable(f"b_{i}", cat=pulp.LpBinary) for i in range(n)]
    
    # SoC_i : État de charge [MWh]
    SoC = [pulp.LpVariable(f"SoC_{i}", lowBound=SoC_min_abs, upBound=SoC_max_abs) 
           for i in range(n + 1)]
    
    # ─────────────────────────────────────────────────────────────────────────
    # FONCTION OBJECTIF (Eq.6)
    # max Δt × Σ (p_bid × d_i - p_ask × c_i)
    # ─────────────────────────────────────────────────────────────────────────
    
    # Note: prix en €/MWh, puissance en MW, dt en h → €
    revenue = pulp.lpSum([
        dt * (prices_bid[i] * d[i] - prices_ask[i] * c[i]) 
        for i in range(n)
    ])
    
    prob += revenue, "Total_Revenue"
    
    # ─────────────────────────────────────────────────────────────────────────
    # CONTRAINTES
    # ─────────────────────────────────────────────────────────────────────────
    
    # Eq.1: Dynamique SOC
    # SoC_{i+1} = SoC_i + η+ × c_i × Δt - d_i × Δt / η-
    prob += SoC[0] == SoC_init_abs, "Initial_SOC"
    
    for i in range(n):
        prob += (
            SoC[i + 1] == SoC[i] + eta_plus * c[i] * dt - d[i] * dt / eta_minus,
            f"SOC_Dynamics_{i}"
        )
    
    # Eq.3: Anti-simultané avec variables binaires
    # c_i × (1 - b_i) = 0 → c_i ≤ P_max × (1 - b_i)
    # d_i × b_i = 0       → d_i ≤ P_max × b_i
    for i in range(n):
        prob += c[i] <= P_max * (1 - b[i]), f"No_Charge_When_Discharge_{i}"
        prob += d[i] <= P_max * b[i], f"No_Discharge_When_Charge_{i}"
    
    # Eq.4: Limite de cycles
    # Σ c_i × Δt ≤ N_cycles_max × SoC_capacity
    max_energy_throughput = config.max_cycles_per_day * config.usable_capacity_mwh
    
    prob += (
        pulp.lpSum([c[i] * dt for i in range(n)]) <= max_energy_throughput,
        "Max_Cycles_Constraint"
    )
    
    # Eq.5: SOC cyclique (optionnel)
    if enforce_cyclic_soc:
        prob += SoC[n] == SoC_init_abs, "Cyclic_SOC"
    
    # ─────────────────────────────────────────────────────────────────────────
    # RÉSOUDRE
    # ─────────────────────────────────────────────────────────────────────────
    
    # Choisir le solveur
    solver = pulp.PULP_CBC_CMD(msg=1 if verbose else 0, timeLimit=60)
    
    if verbose:
        print(f"[MILP] Solving with {n} timesteps...")
    
    prob.solve(solver)
    
    # ─────────────────────────────────────────────────────────────────────────
    # EXTRAIRE LA SOLUTION
    # ─────────────────────────────────────────────────────────────────────────
    
    if prob.status != pulp.LpStatusOptimal:
        status_msg = pulp.LpStatus[prob.status]
        if verbose:
            print(f"[MILP] Non-optimal status: {status_msg}")
        return {
            'status': status_msg,
            'power': np.zeros(n),
            'soc': np.full(n + 1, soc_init),
            'charge': np.zeros(n),
            'discharge': np.zeros(n),
            'revenue': 0.0,
            'cycles': 0.0,
            'success': False
        }
    
    # Extraire les valeurs
    c_opt = np.array([pulp.value(c[i]) for i in range(n)])
    d_opt = np.array([pulp.value(d[i]) for i in range(n)])
    b_opt = np.array([pulp.value(b[i]) for i in range(n)])
    SoC_opt = np.array([pulp.value(SoC[i]) for i in range(n + 1)])
    
    # Nettoyer les petites valeurs numériques
    c_opt = np.where(c_opt < 1e-6, 0, c_opt)
    d_opt = np.where(d_opt < 1e-6, 0, d_opt)
    
    # Puissance nette (convention: + = décharge, - = charge)
    power_net = d_opt - c_opt  # MW
    
    # Revenue
    revenue_opt = pulp.value(prob.objective)
    
    # Cycles effectués
    energy_charged = np.sum(c_opt * dt)  # MWh
    cycles = energy_charged / config.usable_capacity_mwh
    
    # Actions
    actions = []
    for i in range(n):
        if d_opt[i] > 0.001:
            actions.append('discharge')
        elif c_opt[i] > 0.001:
            actions.append('charge')
        else:
            actions.append('idle')
    
    return {
        'status': 'Optimal',
        'power': power_net * 1000,          # Convertir en kW
        'soc': SoC_opt / SoC_cap,           # Convertir en fraction
        'charge': c_opt * 1000,             # kW
        'discharge': d_opt * 1000,          # kW
        'binary': b_opt,
        'revenue': revenue_opt,
        'cycles': cycles,
        'energy_charged_mwh': energy_charged,
        'actions': actions,
        'success': True
    }


# ════════════════════════════════════════════════════════════════════════════════
# PROCESS DATA
# ════════════════════════════════════════════════════════════════════════════════

def process_data_paper(
    file_path: str,
    output_dir: str,
    config: BatteryConfig = DEFAULT_CONFIG,
    verbose: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Traite les données avec la formulation MILP du paper.
    """
    
    print(f"\n{'═'*80}")
    print("BATTERY OPTIMIZER - PAPER FORMULATION (MILP)")
    print(f"{'═'*80}")
    
    print(f"\n📋 CONFIGURATION:")
    print(f"   Capacité:         {config.capacity_mwh * 1000:.0f} kWh")
    print(f"   Puissance max:    {config.max_power_mw * 1000:.0f} kW")
    print(f"   Efficacité η+:    {config.eta_charge:.1%}")
    print(f"   Efficacité η-:    {config.eta_discharge:.1%}")
    print(f"   SOC Range:        {config.soc_min:.0%} - {config.soc_max:.0%}")
    print(f"   Max cycles/jour:  {config.max_cycles_per_day}")
    print(f"   Δt:               {config.delta_t * 60:.0f} min")
    
    # Charger données
    print(f"\n[LOAD] {file_path}...")
    df = pd.read_csv(file_path)
    
    # Parser datetime
    if 'datetime' not in df.columns:
        if 'minute' in df.columns:
            df['datetime'] = pd.to_datetime(
                df['date'].astype(str) + ' ' + 
                df['hour'].astype(str).str.zfill(2) + ':' + 
                df['minute'].astype(str).str.zfill(2) + ':00'
            )
        else:
            df['datetime'] = pd.to_datetime(
                df['date'].astype(str) + ' ' + 
                df['hour'].astype(str).str.zfill(2) + ':00:00'
            )
    else:
        df['datetime'] = pd.to_datetime(df['datetime'])
    
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    df = df.sort_values('datetime').reset_index(drop=True)
    df['date_only'] = df['datetime'].dt.date
    df['year'] = df['datetime'].dt.year
    
    print(f"[OK] {len(df):,} enregistrements")
    print(f"     Période: {df['datetime'].min()} → {df['datetime'].max()}")
    
    # Process
    results = []
    daily = []
    
    dates = df['date_only'].unique()
    soc_init = config.initial_soc
    
    print(f"\n[OPT] Traitement de {len(dates)} jours avec MILP...")
    
    total_revenue = 0.0
    total_cycles = 0.0
    
    for i, date in enumerate(dates):
        day_data = df[df['date_only'] == date]
        year = day_data['year'].iloc[0]
        
        # Resampler à 15 minutes
        day_df = pd.DataFrame(
            {'price': day_data['price'].values},
            index=pd.to_datetime(day_data['datetime'].values)
        )
        day_df = day_df.resample('15min').mean().interpolate()
        
        if len(day_df) != config.timesteps_per_day:
            if len(day_df) > config.timesteps_per_day:
                day_df = day_df.iloc[:config.timesteps_per_day]
            else:
                continue
        
        prices = np.nan_to_num(day_df['price'].values, nan=50.0)
        
        # ─────────────────────────────────────────────────────────────────────
        # OPTIMISER (MILP Paper)
        # ─────────────────────────────────────────────────────────────────────
        
        result = optimize_milp_paper(
            prices=prices,
            soc_init=soc_init,
            config=config,
            enforce_cyclic_soc=True,
            verbose=False
        )
        
        if not result['success']:
            print(f"   [WARN] Day {date}: {result['status']}")
            continue
        
        # MAJ SOC pour jour suivant (SOC cyclique, donc = soc_init)
        soc_init = result['soc'][-1]
        
        total_revenue += result['revenue']
        total_cycles += result['cycles']
        
        # Stocker résultats détaillés
        timestamps = day_df.index.to_pydatetime()
        
        for t in range(config.timesteps_per_day):
            ts = timestamps[t]
            
            results.append({
                'datetime': ts,
                'date': date,
                'hour': ts.hour,
                'minute': ts.minute,
                'timestep': t,
                'price': prices[t],
                'power_kw': result['power'][t],
                'charge_kw': result['charge'][t],
                'discharge_kw': result['discharge'][t],
                'soc': result['soc'][t],
                'energy_kwh': result['soc'][t] * config.capacity_mwh * 1000,
                'action': result['actions'][t],
                'binary_b': result['binary'][t],
            })
        
        # Résumé journalier
        daily.append({
            'date': date,
            'year': year,
            'revenue': result['revenue'],
            'cycles': result['cycles'],
            'energy_charged_kwh': result['energy_charged_mwh'] * 1000,
            'price_min': prices.min(),
            'price_max': prices.max(),
            'price_spread': prices.max() - prices.min(),
            'final_soc': result['soc'][-1],
            'n_charge_periods': sum(1 for a in result['actions'] if a == 'charge'),
            'n_discharge_periods': sum(1 for a in result['actions'] if a == 'discharge'),
        })
        
        if (i + 1) % 50 == 0:
            avg_rev = total_revenue / (i + 1)
            avg_cyc = total_cycles / (i + 1)
            print(f"   {i+1}/{len(dates)} | Rev: €{total_revenue:,.0f} | "
                  f"Moy: €{avg_rev:.1f}/j | Cycles: {avg_cyc:.2f}/j")
    
    results_df = pd.DataFrame(results)
    daily_df = pd.DataFrame(daily)
    
    # ─────────────────────────────────────────────────────────────────────────
    # VÉRIFICATIONS
    # ─────────────────────────────────────────────────────────────────────────
    
    print(f"\n{'═'*80}")
    print("VÉRIFICATIONS (Contraintes Paper)")
    print(f"{'═'*80}")
    
    # Vérifier anti-simultané (Eq.3)
    simultaneous = results_df[
        (results_df['charge_kw'] > 1) & (results_df['discharge_kw'] > 1)
    ]
    if len(simultaneous) > 0:
        print(f"❌ Eq.3 VIOLÉE: {len(simultaneous)} cas de charge+décharge simultanée!")
    else:
        print(f"✅ Eq.3 OK: Aucune charge+décharge simultanée")
    
    # Vérifier limites puissance (Eq.2)
    power_violations = results_df[
        (results_df['charge_kw'] > config.max_power_mw * 1000 + 1) |
        (results_df['discharge_kw'] > config.max_power_mw * 1000 + 1)
    ]
    if len(power_violations) > 0:
        print(f"❌ Eq.2 VIOLÉE: {len(power_violations)} dépassements de puissance!")
    else:
        print(f"✅ Eq.2 OK: Puissance max respectée")
    
    # Vérifier cycles (Eq.4)
    cycles_violations = daily_df[daily_df['cycles'] > config.max_cycles_per_day + 0.1]
    if len(cycles_violations) > 0:
        print(f"❌ Eq.4 VIOLÉE: {len(cycles_violations)} jours avec trop de cycles!")
    else:
        print(f"✅ Eq.4 OK: Max {config.max_cycles_per_day} cycles/jour respecté")
    
    # Vérifier SOC bounds
    soc_violations = results_df[
        (results_df['soc'] < config.soc_min - 0.01) |
        (results_df['soc'] > config.soc_max + 0.01)
    ]
    if len(soc_violations) > 0:
        print(f"❌ SOC BOUNDS: {len(soc_violations)} violations!")
    else:
        print(f"✅ SOC bounds OK: [{config.soc_min:.0%}, {config.soc_max:.0%}]")
    
    # Distribution actions
    action_counts = results_df['action'].value_counts()
    print(f"\n📊 Distribution des actions:")
    for action, count in action_counts.items():
        pct = count / len(results_df) * 100
        print(f"   {action}: {count:,} ({pct:.1f}%)")
    
    return results_df, daily_df


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    
    file_path = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_da_4years_hybrid.csv"
    output_dir = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT"
    
    # Configuration selon le paper
    config = BatteryConfig(
        capacity_mwh=0.9,           # 900 kWh
        max_power_mw=0.9,           # 900 kW
        eta_charge=0.97,            # η+
        eta_discharge=0.97,         # η-
        soc_min=0.20,
        soc_max=0.80,
        max_cycles_per_day=3.0,     # N_cycles_max
        delta_t=0.25,               # 15 min
        initial_soc=0.50,
    )
    
    results_df, daily_df = process_data_paper(
        file_path, output_dir, config, verbose=False
    )
    
    # Sauvegarder
    results_df.to_csv(f"{output_dir}/battery_schedule_paper_milp.csv", index=False)
    daily_df.to_csv(f"{output_dir}/battery_daily_paper_milp.csv", index=False)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # RÉSUMÉ
    # ═══════════════════════════════════════════════════════════════════════════
    
    print(f"\n{'═'*80}")
    print("RÉSUMÉ - FORMULATION PAPER (MILP)")
    print(f"{'═'*80}")
    
    total_rev = daily_df['revenue'].sum()
    total_days = len(daily_df)
    total_years = total_days / 365
    
    print(f"\n💰 REVENUE:")
    print(f"   Total:           €{total_rev:,.2f}")
    print(f"   Par an:          €{total_rev/total_years:,.2f}")
    print(f"   Par jour (moy):  €{daily_df['revenue'].mean():,.2f}")
    print(f"   Meilleur jour:   €{daily_df['revenue'].max():,.2f}")
    
    print(f"\n🔄 CYCLES:")
    print(f"   Total:           {daily_df['cycles'].sum():,.1f}")
    print(f"   Par jour (moy):  {daily_df['cycles'].mean():.2f}")
    print(f"   Par jour (max):  {daily_df['cycles'].max():.2f}")
    
    # Revenue par année
    print(f"\n📅 REVENUE PAR ANNÉE:")
    for year in sorted(daily_df['year'].unique()):
        year_data = daily_df[daily_df['year'] == year]
        year_rev = year_data['revenue'].sum()
        year_cyc = year_data['cycles'].mean()
        print(f"   {year}: €{year_rev:,.2f} ({len(year_data)} jours, {year_cyc:.2f} cycles/jour)")
    
    # Top 10
    print(f"\n🏆 TOP 10 MEILLEURS JOURS:")
    top10 = daily_df.nlargest(10, 'revenue')[['date', 'revenue', 'cycles', 'price_spread']]
    print(top10.to_string(index=False))
    
    print(f"\n📁 FICHIERS:")
    print(f"   - {output_dir}/battery_schedule_paper_milp.csv")
    print(f"   - {output_dir}/battery_daily_paper_milp.csv")
    
    print(f"\n{'═'*80}")
    print("✅ OPTIMISATION MILP TERMINÉE - FORMULATION PAPER EXACTE")
    print("   Eq.1 ✓ Dynamique SOC")
    print("   Eq.2 ✓ Limites puissance")
    print("   Eq.3 ✓ Anti-simultané (binaire)")
    print("   Eq.4 ✓ Limite cycles")
    print("   Eq.5 ✓ SOC cyclique")
    print("   Eq.6 ✓ Maximisation revenue")
    print(f"{'═'*80}")


# 
# WRAPPER FOR APP2.PY
# 

class BESSOptimizerMILP:
    def __init__(self,
                 capacity_kwh: float = 900.0,
                 max_power_kw: float = 900.0,
                 efficiency: float = 0.94,
                 max_cycles: int = 3,
                 dt_hours: float = 0.25):
        
        eff_one_way = np.sqrt(efficiency)
        
        self.config = BatteryConfig(
            capacity_mwh=capacity_kwh / 1000.0,
            max_power_mw=max_power_kw / 1000.0,
            eta_charge=eff_one_way,
            eta_discharge=eff_one_way,
            max_cycles_per_day=float(max_cycles),
            delta_t=dt_hours,
            soc_min=0.0,
            soc_max=1.0 
        )
        self.capacity_kwh = capacity_kwh

    def optimize(self, price_forecast: np.ndarray, soc_init: float = 0.5, **kwargs) -> Dict:
        prices = np.array(price_forecast, dtype=float)
        
        result = optimize_milp_paper(
            prices=prices,
            soc_init=soc_init,
            config=self.config,
            enforce_cyclic_soc=True,
            verbose=False
        )
        
        if not result['success']:
             n = len(prices)
             return {
                'power': np.zeros(n),
                'soc': np.full(n+1, soc_init * self.capacity_kwh),
                'revenue': 0.0,
                'cycles': 0.0,
                'success': False,
                'analysis': {'error': result.get('status', 'Unknown error')}
            }

        return {
            'power': result['power'],
            'soc': result['soc'] * self.capacity_kwh,
            'revenue': result['revenue'],
            'cycles': result['cycles'],
            'success': True,
            'analysis': {
                'status': result['status'],
                'binary_vars': result['binary'].tolist()
            }
        }
