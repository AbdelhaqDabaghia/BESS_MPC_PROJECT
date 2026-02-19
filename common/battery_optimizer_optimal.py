#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
BATTERY DAY-AHEAD OPTIMIZATION - "OPTIMAL CYCLING" STRATEGY
═══════════════════════════════════════════════════════════════════════════════

Strategy:
1. Sort timesteps by price (cheapest → most expensive)
2. Charge during the CHEAPEST timesteps
3. Discharge during the MOST EXPENSIVE timesteps
4. Execute at MAX POWER to complete cycles quickly
5. Chain up to N cycles per day

This approach guarantees maximum arbitrage by always buying at lowest prices
and selling at highest prices, regardless of when they occur in the day.

Author: BESS MPC Project
Version: 5.0 - Optimal Cycling
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict, List
import os


@dataclass
class BatteryConfig:
    """Battery configuration parameters"""
    max_power_kw: float = 900.0
    capacity_kwh: float = 900.0
    soc_min: float = 0.20
    soc_max: float = 0.80
    efficiency: float = 0.94
    initial_soc: float = 0.50
    timesteps_per_day: int = 96
    dt_hours: float = 0.25
    
    # Cycling parameters
    max_cycles_per_day: float = 4.0      # Max cycles per day
    min_spread_eur: float = 5.0          # Minimum spread to trade
    
    @property
    def usable_capacity_kwh(self) -> float:
        return self.capacity_kwh * (self.soc_max - self.soc_min)
    
    @property
    def one_way_efficiency(self) -> float:
        return np.sqrt(self.efficiency)
    
    @property
    def timesteps_per_full_charge(self) -> int:
        """Timesteps needed to fully charge at max power"""
        energy_needed = self.usable_capacity_kwh
        energy_per_timestep = self.max_power_kw * self.dt_hours * self.one_way_efficiency
        return int(np.ceil(energy_needed / energy_per_timestep))


DEFAULT_CONFIG = BatteryConfig()


def optimize_optimal_cycling(
    prices: np.ndarray,
    soc_init: float = 0.5,
    config: BatteryConfig = DEFAULT_CONFIG,
    verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, float, Dict]:
    """
    Optimal Cycling Strategy:
    
    1. Calculate how many complete cycles we can do
    2. For each cycle:
       - Find the N cheapest timesteps not yet used → CHARGE
       - Find the N most expensive timesteps not yet used → DISCHARGE
    3. Sort actions chronologically and execute
    
    This guarantees we always buy at the lowest available prices
    and sell at the highest available prices.
    """
    n = len(prices)
    eta = config.one_way_efficiency
    dt = config.dt_hours
    C = config.capacity_kwh
    P_max = config.max_power_kw
    soc_min_kwh = config.soc_min * C
    soc_max_kwh = config.soc_max * C
    usable = config.usable_capacity_kwh
    
    # Energy per timestep at max power
    energy_per_charge_ts = P_max * dt * eta  # kWh stored
    energy_per_discharge_ts = P_max * dt / eta  # kWh extracted
    
    # Timesteps needed per charge/discharge
    ts_per_charge = int(np.ceil(usable / energy_per_charge_ts))
    ts_per_discharge = int(np.ceil(usable / energy_per_discharge_ts))
    
    # Initialize outputs
    power = np.zeros(n)
    soc = np.zeros(n + 1)
    soc[0] = soc_init * C
    
    analysis = {
        'spread': 0,
        'action': 'IDLE',
        'cycles_planned': 0,
        'cycles_executed': 0,
    }
    
    # Sort timesteps by price
    sorted_indices = np.argsort(prices)
    cheapest = sorted_indices[:n//2]  # Bottom half = cheap
    expensive = sorted_indices[n//2:][::-1]  # Top half = expensive (reversed for highest first)
    
    # Calculate price spread
    avg_cheap = np.mean(prices[cheapest[:ts_per_charge]])
    avg_expensive = np.mean(prices[expensive[:ts_per_discharge]])
    spread = avg_expensive - avg_cheap
    
    analysis['spread'] = spread
    analysis['avg_charge_price'] = avg_cheap
    analysis['avg_discharge_price'] = avg_expensive
    
    # Check if trading is profitable
    min_profitable_spread = avg_cheap * (1 / config.efficiency - 1) + config.min_spread_eur
    
    if spread < min_profitable_spread:
        for t in range(n):
            soc[t + 1] = soc[t]
        analysis['action'] = 'IDLE'
        analysis['reason'] = f"Spread {spread:.1f}€ < min {min_profitable_spread:.1f}€"
        return power, soc / C, 0.0, analysis
    
    # Plan cycles
    max_cycles = int(config.max_cycles_per_day)
    
    # Calculate how many timesteps we need per cycle
    ts_per_cycle = ts_per_charge + ts_per_discharge
    
    # How many complete cycles can fit?
    possible_cycles = min(max_cycles, n // ts_per_cycle)
    
    if possible_cycles == 0:
        for t in range(n):
            soc[t + 1] = soc[t]
        analysis['action'] = 'IDLE'
        analysis['reason'] = "Not enough timesteps for a cycle"
        return power, soc / C, 0.0, analysis
    
    # Assign timesteps to actions
    # action_map: -1 = charge, 0 = idle, +1 = discharge
    action_map = np.zeros(n, dtype=int)
    
    charge_ts_used = 0
    discharge_ts_used = 0
    
    # Allocate cheapest timesteps for charging (up to possible_cycles × ts_per_charge)
    charge_needed = possible_cycles * ts_per_charge
    for idx in cheapest:
        if charge_ts_used >= charge_needed:
            break
        action_map[idx] = -1  # Charge
        charge_ts_used += 1
    
    # Allocate most expensive timesteps for discharging
    discharge_needed = possible_cycles * ts_per_discharge
    for idx in expensive:
        if discharge_ts_used >= discharge_needed:
            break
        if action_map[idx] == 0:  # Don't override charge timesteps
            action_map[idx] = 1  # Discharge
            discharge_ts_used += 1
    
    analysis['action'] = f"{possible_cycles}_CYCLES"
    analysis['cycles_planned'] = possible_cycles
    analysis['charge_timesteps'] = charge_ts_used
    analysis['discharge_timesteps'] = discharge_ts_used
    
    # Execute the schedule sequentially
    for t in range(n):
        current_soc = soc[t]
        
        if action_map[t] == -1:  # CHARGE
            if current_soc < soc_max_kwh:
                energy_in = min(P_max * dt * eta, soc_max_kwh - current_soc)
                actual_power = energy_in / (dt * eta) if dt * eta > 0 else 0
                soc[t + 1] = current_soc + energy_in
                power[t] = -actual_power  # Negative = buying
            else:
                soc[t + 1] = current_soc
                
        elif action_map[t] == 1:  # DISCHARGE
            if current_soc > soc_min_kwh:
                energy_out = min(P_max * dt / eta, current_soc - soc_min_kwh)
                actual_power = energy_out * eta / dt if dt > 0 else 0
                soc[t + 1] = current_soc - energy_out
                power[t] = actual_power  # Positive = selling
            else:
                soc[t + 1] = current_soc
        else:
            soc[t + 1] = current_soc
    
    # Calculate revenue
    revenue = np.sum(power * prices * dt / 1000)
    
    # Calculate actual cycles
    energy_cycled = np.sum(np.abs(power)) * dt
    cycles = energy_cycled / (2 * usable)
    
    analysis['revenue'] = revenue
    analysis['cycles_executed'] = cycles
    analysis['final_soc'] = soc[-1] / C
    
    return power, soc / C, revenue, analysis


def process_data_optimal(
    file_path: str,
    output_dir: str,
    config: BatteryConfig = DEFAULT_CONFIG,
    verbose: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Process price data using Optimal Cycling strategy.
    """
    
    print(f"\n{'═'*80}")
    print("BATTERY OPTIMIZATION - OPTIMAL CYCLING ⚡")
    print(f"{'═'*80}")
    
    print(f"\n📋 CONFIGURATION:")
    print(f"   Capacité:        {config.capacity_kwh} kWh")
    print(f"   Puissance max:   {config.max_power_kw} kW")
    print(f"   Efficacité:      {config.efficiency:.1%}")
    print(f"   SOC Range:       {config.soc_min:.0%} - {config.soc_max:.0%}")
    print(f"   Capacité utile:  {config.usable_capacity_kwh:.0f} kWh")
    print(f"   Max cycles/jour: {config.max_cycles_per_day}")
    print(f"   TS/cycle:        ~{config.timesteps_per_full_charge * 2} (charge+discharge)")
    
    # Load data
    print(f"\n[LOAD] Chargement de {file_path}...")
    df = pd.read_csv(file_path)
    
    # Parse datetime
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
    print(f"     Prix: {df['price'].min():.2f} - {df['price'].max():.2f} €/MWh")
    
    # Process each day
    results = []
    daily = []
    
    dates = df['date_only'].unique()
    years = df['year'].unique()
    
    print(f"\n[OPT] Traitement de {len(dates)} jours sur {len(years)} années...")
    
    soc_init = config.initial_soc
    current_year = None
    
    stats = {
        'total_revenue': 0.0,
        'total_cycles': 0.0,
        'idle_days': 0,
    }
    
    for i, date in enumerate(dates):
        year = pd.Timestamp(date).year
        
        if year != current_year:
            current_year = year
            print(f"\n   📅 Année {year} - SOC initial: {soc_init:.1%}")
        
        # Extract day data
        day_data = df[df['date_only'] == date]
        
        # Resample to 15 minutes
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
        
        # Optimize
        power, soc, revenue, analysis = optimize_optimal_cycling(
            prices, soc_init, config, verbose=verbose
        )
        
        # Update SOC for next day
        soc_init = soc[-1]
        
        # Stats
        stats['total_revenue'] += revenue
        stats['total_cycles'] += analysis.get('cycles_executed', 0)
        if 'IDLE' in analysis.get('action', ''):
            stats['idle_days'] += 1
        
        # Store detailed results
        timestamps = day_df.index.to_pydatetime()
        
        for t in range(config.timesteps_per_day):
            ts = timestamps[t]
            p = power[t]
            
            if p > 0.1:
                action = 'discharge'
            elif p < -0.1:
                action = 'charge'
            else:
                action = 'idle'
            
            results.append({
                'datetime': ts,
                'date': date,
                'hour': ts.hour,
                'minute': ts.minute,
                'timestep': t,
                'price': prices[t],
                'power_kw': p,
                'soc': soc[t],
                'energy_kwh': soc[t] * config.capacity_kwh,
                'action': action,
            })
        
        # Store daily summary
        daily.append({
            'date': date,
            'year': year,
            'revenue': revenue,
            'strategy': analysis.get('action', 'IDLE'),
            'spread': analysis.get('spread', 0),
            'cycles': analysis.get('cycles_executed', 0),
            'final_soc': soc[-1],
            'price_min': prices.min(),
            'price_max': prices.max(),
            'avg_charge_price': analysis.get('avg_charge_price', 0),
            'avg_discharge_price': analysis.get('avg_discharge_price', 0),
        })
        
        if (i + 1) % 100 == 0:
            print(f"   {i + 1}/{len(dates)} jours... Revenue: €{stats['total_revenue']:,.2f}")
    
    results_df = pd.DataFrame(results)
    daily_df = pd.DataFrame(daily)
    
    # Verification
    print(f"\n{'═'*80}")
    print("VÉRIFICATIONS")
    print(f"{'═'*80}")
    
    action_counts = results_df['action'].value_counts()
    print(f"\n📊 Distribution des actions:")
    for action, count in action_counts.items():
        pct = count / len(results_df) * 100
        print(f"   {action}: {count:,} ({pct:.1f}%)")
    
    print(f"\n📊 Cycles par jour:")
    cycles_dist = daily_df['cycles'].apply(lambda x: int(round(x))).value_counts().sort_index()
    for n_cycles, count in cycles_dist.items():
        print(f"   {n_cycles} cycle(s): {count} jours")
    
    # Check violations
    power_violations = results_df[results_df['power_kw'].abs() > config.max_power_kw + 1]
    soc_violations = results_df[
        (results_df['soc'] < config.soc_min - 0.01) |
        (results_df['soc'] > config.soc_max + 0.01)
    ]
    
    if len(power_violations) > 0:
        print(f"\n⚠️  {len(power_violations)} violations de puissance!")
    else:
        print(f"\n✅ Aucune violation de puissance")
    
    if len(soc_violations) > 0:
        print(f"⚠️  {len(soc_violations)} violations de SOC!")
    else:
        print(f"✅ Aucune violation de SOC")
    
    return results_df, daily_df


if __name__ == "__main__":
    
    file_path = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_da_4years_hybrid.csv"
    output_dir = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT"
    
    config = BatteryConfig(
        max_power_kw=900,
        capacity_kwh=900,
        soc_min=0.20,
        soc_max=0.80,
        efficiency=0.94,
        initial_soc=0.50,
        
        # Cycling parameters
        max_cycles_per_day=4.0,    # Max 4 cycles per day
        min_spread_eur=5.0,        # Minimum €5 spread
    )
    
    results_df, daily_df = process_data_optimal(
        file_path,
        output_dir,
        config,
        verbose=False
    )
    
    # Save
    results_df.to_csv(f"{output_dir}/battery_schedule_optimal.csv", index=False)
    daily_df.to_csv(f"{output_dir}/battery_daily_summary_optimal.csv", index=False)
    
    # Summary
    print(f"\n{'═'*80}")
    print("RÉSUMÉ FINAL ⚡")
    print(f"{'═'*80}")
    
    print(f"\n📊 REVENUE:")
    print(f"   Total:           €{daily_df['revenue'].sum():,.2f}")
    print(f"   Moyenne/jour:    €{daily_df['revenue'].mean():,.2f}")
    print(f"   Meilleur jour:   €{daily_df['revenue'].max():,.2f}")
    print(f"   Pire jour:       €{daily_df['revenue'].min():,.2f}")
    
    print(f"\n📅 REVENUE PAR ANNÉE:")
    for year in sorted(daily_df['year'].unique()):
        year_rev = daily_df[daily_df['year'] == year]['revenue'].sum()
        year_days = len(daily_df[daily_df['year'] == year])
        avg_per_day = year_rev / year_days if year_days > 0 else 0
        print(f"   {year}: €{year_rev:,.2f} ({year_days} jours, €{avg_per_day:.2f}/jour)")
    
    print(f"\n🔋 CYCLES:")
    print(f"   Cycles totaux:   {daily_df['cycles'].sum():,.2f}")
    print(f"   Cycles/jour:     {daily_df['cycles'].mean():.2f}")
    
    print(f"\n📈 SPREADS DE PRIX:")
    print(f"   Spread moyen:    {daily_df['spread'].mean():.2f} €/MWh")
    print(f"   Spread max:      {daily_df['spread'].max():.2f} €/MWh")
    
    print(f"\n🏆 TOP 10 MEILLEURS JOURS:")
    top10 = daily_df.nlargest(10, 'revenue')[['date', 'revenue', 'spread', 'cycles']]
    print(top10.to_string(index=False))
    
    print(f"\n📉 TOP 5 PIRES JOURS:")
    worst5 = daily_df.nsmallest(5, 'revenue')[['date', 'revenue', 'spread', 'cycles']]
    print(worst5.to_string(index=False))
    
    print(f"\n📁 FICHIERS:")
    print(f"   - {output_dir}/battery_schedule_optimal.csv")
    print(f"   - {output_dir}/battery_daily_summary_optimal.csv")
    
    print(f"\n{'═'*80}")
    print("✅ OPTIMAL CYCLING COMPLETE!")
    print(f"{'═'*80}")
