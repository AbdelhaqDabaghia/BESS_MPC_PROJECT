#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
BATTERY DAY-AHEAD OPTIMIZATION
Dégradation comme CONTRAINTE (pas dans l'objectif)
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
import casadi as ca

# ════════════════════════════════════════════════════════════════════════════════
# BATTERY PARAMETERS
# ════════════════════════════════════════════════════════════════════════════════

MAX_POWER = 900          # kW
CAPACITY = 900           # kWh
TIMESTEPS_PER_DAY = 96   # 15 min intervals
DT = 0.25                # 15 min = 0.25 h
SOC_MIN = 0.2
SOC_MAX = 0.8
EFFICIENCY = 0.94
INITIAL_SOC = 0.5

# ════════════════════════════════════════════════════════════════════════════════
# DEGRADATION CONSTRAINT PARAMETERS
GAMMA = 1.0
NU = 2.0
MAX_DEGRADATION = 2.0

# ════════════════════════════════════════════════════════════════════════════════
# OPTIMIZER USING CASADI
# ════════════════════════════════════════════════════════════════════════════════

def optimize_daily_casadi(prices, soc_init=INITIAL_SOC):
    n = len(prices)
    eta = np.sqrt(EFFICIENCY)

    # CasADi variables
    P_ch = ca.SX.sym('P_ch', n)
    P_disch = ca.SX.sym('P_disch', n)
    SOC = ca.SX.sym('SOC', n + 1)

    # OBJECTIF : maximiser le revenue
    revenue = ca.sum1((P_disch - P_ch) * prices * DT / 1000)
    obj = -revenue  # CasADi minimise par défaut

    # CONTRAINTES
    g = []

    # SOC initial
    g.append(SOC[0] - soc_init)

    # SOC dynamics et bornes
    for t in range(n):
        soc_next = SOC[t] + eta*P_ch[t]*DT - P_disch[t]*DT/eta
        g.append(SOC[t+1] - soc_next)         # SOC dynamics
        g.append(SOC[t] - SOC_MIN*CAPACITY)  # SOC_min
        g.append(SOC_MAX*CAPACITY - SOC[t])  # SOC_max
        g.append(P_ch[t])                     # P_ch ≥ 0
        g.append(MAX_POWER - P_ch[t])         # P_ch ≤ P_max
        g.append(P_disch[t])                  # P_disch ≥ 0
        g.append(MAX_POWER - P_disch[t])      # P_disch ≤ P_max

    # Contrainte dégradation F4
    F4 = ca.sum1(GAMMA * ((P_ch + P_disch)/MAX_POWER)**NU)
    g.append(F4 - MAX_DEGRADATION)

    # Définir le NLP
    w = ca.vertcat(P_ch, P_disch, SOC)
    nlp = {'x': w, 'f': obj, 'g': ca.vertcat(*g)}

    # Solver
    solver = ca.nlpsol('solver', 'ipopt', nlp, {'ipopt.print_level':0, 'print_time':0})

    # Bornes
    lbx = [0]*n + [0]*n + [SOC_MIN*CAPACITY]*(n+1)
    ubx = [MAX_POWER]*n + [MAX_POWER]*n + [SOC_MAX*CAPACITY]*(n+1)
    lbg = [0]*(len(g)-1) + [-ca.inf]  # toutes contraintes ≥0 sauf F4 ≤ MAX_DEGRADATION
    ubg = [ca.inf]*(len(g)-1) + [0]   # F4 ≤ D_max

    # Résolution
    sol = solver(lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
    sol_val = sol['x'].full().flatten()
    P_ch_opt = sol_val[:n]
    P_disch_opt = sol_val[n:2*n]
    SOC_opt = sol_val[2*n:]

    power = P_disch_opt - P_ch_opt
    revenue_val = np.sum(power * prices * DT / 1000)
    F4_val = np.sum(GAMMA * ((P_ch_opt + P_disch_opt)/MAX_POWER)**NU)
    cycles = np.sum(P_ch_opt + P_disch_opt) * DT / (2 * CAPACITY * (SOC_MAX - SOC_MIN))

    return power, SOC_opt, revenue_val, F4_val, cycles


# ════════════════════════════════════════════════════════════════════════════════
# PROCESS DATA
# ════════════════════════════════════════════════════════════════════════════════

def process_data_casadi(file_path):
    print(f"\n{'='*80}")
    print("OPTIMISATION BATTERIE - DÉGRADATION COMME CONTRAINTE")
    print(f"{'='*80}")

    df = pd.read_csv(file_path)
    if 'datetime' not in df.columns:
        if 'minute' in df.columns:
            df['datetime'] = pd.to_datetime(df['date'].astype(str) + ' ' +
                                            df['hour'].astype(str).str.zfill(2) + ':' +
                                            df['minute'].astype(str).str.zfill(2) + ':00')
        else:
            df['datetime'] = pd.to_datetime(df['date'].astype(str) + ' ' +
                                            df['hour'].astype(str).str.zfill(2) + ':00:00')
    else:
        df['datetime'] = pd.to_datetime(df['datetime'])
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    df = df.sort_values('datetime').reset_index(drop=True)
    df['date_only'] = df['datetime'].dt.date

    print(f"[LOAD] {len(df):,} records | {df['datetime'].min()} → {df['datetime'].max()}")
    results, daily = [], []
    soc_init = INITIAL_SOC
    dates = df['date_only'].unique()
    print(f"[OPT] {len(dates)} days...")

    for i, date in enumerate(dates):
        day_data = df[df['date_only'] == date]
        day_df = pd.DataFrame({'price': day_data['price'].values}, 
                               index=pd.to_datetime(day_data['datetime'].values))
        day_df = day_df.resample('15min').mean().interpolate()
        if len(day_df) != TIMESTEPS_PER_DAY:
            if len(day_df) > TIMESTEPS_PER_DAY:
                day_df = day_df.iloc[:TIMESTEPS_PER_DAY]
            else:
                continue
        prices = np.nan_to_num(day_df['price'].values, nan=50.0)
        power, soc, revenue, F4, cycles = optimize_daily_casadi(prices, soc_init)
        soc_init = soc[-1]

        timestamps = day_df.index.to_pydatetime()
        for t in range(TIMESTEPS_PER_DAY):
            ts = timestamps[t]
            results.append({
                'datetime': ts, 'date': date, 'hour': ts.hour, 'minute': ts.minute,
                'timestep': t, 'price': prices[t], 'power_kw': -power[t],                
                'soc': soc[t] / CAPACITY, 'energy_kwh': soc[t],
                'action': 'charge' if power[t] < -0.1 else ('discharge' if power[t] > 0.1 else 'idle'),
            })

        daily.append({
            'date': date, 'revenue': revenue, 'F4_degradation': F4,
            'equivalent_cycles': cycles, 'avg_price': prices.mean(),
            'min_price': prices.min(), 'max_price': prices.max(),
            'price_spread': prices.max() - prices.min()
        })

        if (i + 1) % 100 == 0:
            print(f"     {i + 1}/{len(dates)} days...")

    return pd.DataFrame(results), pd.DataFrame(daily)


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    file_path = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_da_4years_hybrid.csv"
    output_dir = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT"

    results_df, daily_df = process_data_casadi(file_path)
    results_df.to_csv(f"{output_dir}/battery_schedule_detailed_casadi.csv", index=False)
    daily_df.to_csv(f"{output_dir}/battery_daily_summary_casadi.csv", index=False)

    # Summary
    print("\n" + "="*80)
    print("RÉSUMÉ")
    print("="*80)
    print(f"\n📊 REVENUE:")
    print(f"   Total:        €{daily_df['revenue'].sum():,.2f}")
    print(f"   Moyenne/jour: €{daily_df['revenue'].mean():,.2f}")

    print(f"\n🔋 CONTRAINTE DÉGRADATION (F4 ≤ {MAX_DEGRADATION}):")
    print(f"   F4 moyenne:   {daily_df['F4_degradation'].mean():.4f}")
    print(f"   F4 max:       {daily_df['F4_degradation'].max():.4f}")
    print(f"   Cycles/jour:  {daily_df['equivalent_cycles'].mean():.3f}")