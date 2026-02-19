#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
BATTERY DAY-AHEAD OPTIMIZATION - "MULTI-WAVE SCALPING" STRATEGY
═══════════════════════════════════════════════════════════════════════════════

Strategy:
1. Find ALL significant price movements (local min → local max)
2. Trade MULTIPLE times per day if profitable
3. Prioritize the BEST movements (highest profit potential)
4. Respect degradation constraint (max ~2 cycles/day)

Author: BESS MPC Project
Version: 4.0 - Multi-Wave Scalping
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
    
    # Multi-wave parameters
    min_spread_eur: float = 5.0          # Minimum spread to trade (€/MWh)
    max_cycles_per_day: float = 2.0      # Max cycles per day (degradation limit)
    smoothing_window: int = 4            # Smoothing window for noise reduction
    
    @property
    def usable_capacity_kwh(self) -> float:
        return self.capacity_kwh * (self.soc_max - self.soc_min)
    
    @property
    def one_way_efficiency(self) -> float:
        return np.sqrt(self.efficiency)


DEFAULT_CONFIG = BatteryConfig()


def find_local_extrema(prices: np.ndarray, window: int = 4) -> Tuple[List[int], List[int]]:
    """
    Find local minima and maxima in price series.
    Uses smoothing to reduce noise.
    """
    # Smooth prices
    kernel = np.ones(window) / window
    if len(prices) > window:
        smoothed = np.convolve(prices, kernel, mode='same')
    else:
        smoothed = prices.copy()
    
    minima = []
    maxima = []
    
    for i in range(1, len(smoothed) - 1):
        if smoothed[i] < smoothed[i-1] and smoothed[i] < smoothed[i+1]:
            minima.append(i)
        elif smoothed[i] > smoothed[i-1] and smoothed[i] > smoothed[i+1]:
            maxima.append(i)
    
    # Add endpoints if they are extrema
    if len(smoothed) > 1:
        if smoothed[0] < smoothed[1]:
            minima.insert(0, 0)
        elif smoothed[0] > smoothed[1]:
            maxima.insert(0, 0)
        
        if smoothed[-1] < smoothed[-2]:
            minima.append(len(smoothed) - 1)
        elif smoothed[-1] > smoothed[-2]:
            maxima.append(len(smoothed) - 1)
    
    return minima, maxima


def find_trading_opportunities(
    prices: np.ndarray,
    config: BatteryConfig
) -> List[Dict]:
    """
    Find all valid trading opportunities (min → max pairs).
    Returns list of opportunities sorted by profit potential.
    """
    minima, maxima = find_local_extrema(prices, config.smoothing_window)
    
    opportunities = []
    
    # For each minimum, find the best maximum AFTER it
    for min_idx in minima:
        best_max_idx = None
        best_spread = 0
        
        for max_idx in maxima:
            if max_idx > min_idx:  # Maximum must come after minimum
                spread = prices[max_idx] - prices[min_idx]
                if spread > best_spread:
                    best_spread = spread
                    best_max_idx = max_idx
        
        if best_max_idx is not None and best_spread >= config.min_spread_eur:
            # Calculate expected profit
            # Profit = spread × capacity × efficiency - costs
            energy_kwh = config.usable_capacity_kwh
            profit = best_spread * energy_kwh * config.efficiency / 1000
            
            opportunities.append({
                'charge_start': min_idx,
                'discharge_start': best_max_idx,
                'spread': best_spread,
                'profit': profit,
                'charge_price': prices[min_idx],
                'discharge_price': prices[best_max_idx],
            })
    
    # Also check max → min (for HIGH_FIRST patterns)
    for max_idx in maxima:
        best_min_idx = None
        best_spread = 0
        
        for min_idx in minima:
            if min_idx > max_idx:  # Minimum must come after maximum
                spread = prices[max_idx] - prices[min_idx]
                if spread > best_spread:
                    best_spread = spread
                    best_min_idx = min_idx
        
        if best_min_idx is not None and best_spread >= config.min_spread_eur:
            energy_kwh = config.usable_capacity_kwh
            profit = best_spread * energy_kwh * config.efficiency / 1000
            
            opportunities.append({
                'discharge_start': max_idx,
                'charge_start': best_min_idx,
                'spread': best_spread,
                'profit': profit,
                'charge_price': prices[best_min_idx],
                'discharge_price': prices[max_idx],
                'high_first': True,
            })
    
    # Sort by profit (highest first)
    opportunities.sort(key=lambda x: x['profit'], reverse=True)
    
    return opportunities


def select_non_overlapping_trades(
    opportunities: List[Dict],
    n_timesteps: int,
    max_cycles: float
) -> List[Dict]:
    """
    Select the best non-overlapping trading opportunities.
    Respects max cycles per day constraint.
    """
    if not opportunities:
        return []
    
    selected = []
    used_timesteps = set()
    total_cycles = 0.0
    
    for opp in opportunities:
        # Check if we've used up our cycles
        if total_cycles >= max_cycles:
            break
        
        # Get the range of timesteps this trade would use
        start = min(opp['charge_start'], opp['discharge_start'])
        end = max(opp['charge_start'], opp['discharge_start'])
        
        # Check for overlap with already selected trades
        trade_range = set(range(start, end + 1))
        if trade_range & used_timesteps:
            continue
        
        # Select this trade
        selected.append(opp)
        used_timesteps.update(trade_range)
        total_cycles += 1.0  # Each trade = 1 cycle
    
    return selected


def optimize_multi_wave(
    prices: np.ndarray,
    soc_init: float = 0.5,
    config: BatteryConfig = DEFAULT_CONFIG,
    verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, float, Dict]:
    """
    Multi-wave optimization: capture ALL significant price movements.
    """
    n = len(prices)
    eta = config.one_way_efficiency
    dt = config.dt_hours
    C = config.capacity_kwh
    P_max = config.max_power_kw
    soc_min_kwh = config.soc_min * C
    soc_max_kwh = config.soc_max * C
    usable = config.usable_capacity_kwh
    
    # Initialize outputs
    power = np.zeros(n)
    soc = np.zeros(n + 1)
    soc[0] = soc_init * C
    
    analysis = {
        'spread': 0,
        'action': 'IDLE',
        'trades': [],
        'opportunities_found': 0,
    }
    
    # Find trading opportunities
    opportunities = find_trading_opportunities(prices, config)
    analysis['opportunities_found'] = len(opportunities)
    
    if not opportunities:
        for t in range(n):
            soc[t + 1] = soc[t]
        return power, soc / C, 0.0, analysis
    
    # Select best non-overlapping trades
    selected_trades = select_non_overlapping_trades(
        opportunities, n, config.max_cycles_per_day
    )
    
    if not selected_trades:
        for t in range(n):
            soc[t + 1] = soc[t]
        return power, soc / C, 0.0, analysis
    
    analysis['trades'] = selected_trades
    analysis['action'] = f"{len(selected_trades)}_TRADES"
    analysis['spread'] = max(t['spread'] for t in selected_trades)
    
    # Sort trades by time (first action first)
    selected_trades.sort(key=lambda x: min(x['charge_start'], x['discharge_start']))
    
    # Create action schedule
    # Format: (timestep, action, target_trade_idx)
    # action: 'charge_start', 'charge_end', 'discharge_start', 'discharge_end'
    
    actions = []
    for idx, trade in enumerate(selected_trades):
        is_high_first = trade.get('high_first', False)
        
        if is_high_first:
            # Discharge first, then charge
            actions.append((trade['discharge_start'], 'discharge_start', idx))
            actions.append((trade['charge_start'], 'charge_start', idx))
        else:
            # Charge first, then discharge
            actions.append((trade['charge_start'], 'charge_start', idx))
            actions.append((trade['discharge_start'], 'discharge_start', idx))
    
    actions.sort(key=lambda x: x[0])
    
    # Execute the schedule
    current_mode = 'idle'  # 'idle', 'charging', 'discharging'
    current_trade_idx = -1
    
    # Calculate power for full cycle in remaining time
    # For each trade, we want to complete charge/discharge quickly but not too fast
    
    action_idx = 0
    for t in range(n):
        current_soc = soc[t]
        
        # Check if there's an action at this timestep
        while action_idx < len(actions) and actions[action_idx][0] == t:
            action_t, action_type, trade_idx = actions[action_idx]
            
            if action_type == 'charge_start':
                current_mode = 'charging'
                current_trade_idx = trade_idx
            elif action_type == 'discharge_start':
                current_mode = 'discharging'
                current_trade_idx = trade_idx
            
            action_idx += 1
        
        # Check if the current operation should end
        if current_mode == 'charging':
            if current_soc >= soc_max_kwh:
                current_mode = 'idle'
        elif current_mode == 'discharging':
            if current_soc <= soc_min_kwh:
                current_mode = 'idle'
        
        # Execute current mode
        if current_mode == 'charging':
            room = soc_max_kwh - current_soc
            if room > 0:
                # Use max power to complete quickly
                energy_in = min(P_max * dt * eta, room)
                actual_power = energy_in / (dt * eta) if dt * eta > 0 else 0
                soc[t + 1] = current_soc + energy_in
                power[t] = -actual_power  # Negative = buying
            else:
                soc[t + 1] = current_soc
                current_mode = 'idle'
                
        elif current_mode == 'discharging':
            available = current_soc - soc_min_kwh
            if available > 0:
                # Use max power to complete quickly
                energy_out = min(P_max * dt / eta, available)
                actual_power = energy_out * eta / dt if dt > 0 else 0
                soc[t + 1] = current_soc - energy_out
                power[t] = actual_power  # Positive = selling
            else:
                soc[t + 1] = current_soc
                current_mode = 'idle'
        else:
            soc[t + 1] = current_soc
    
    # Calculate revenue
    revenue = np.sum(power * prices * dt / 1000)
    
    # Calculate cycles
    energy_cycled = np.sum(np.abs(power)) * dt
    cycles = energy_cycled / (2 * usable)
    
    analysis['revenue'] = revenue
    analysis['cycles'] = cycles
    analysis['final_soc'] = soc[-1] / C
    
    return power, soc / C, revenue, analysis


def process_data_multi_wave(
    file_path: str,
    output_dir: str,
    config: BatteryConfig = DEFAULT_CONFIG,
    verbose: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Process price data using Multi-Wave strategy.
    """
    
    print(f"\n{'═'*80}")
    print("BATTERY OPTIMIZATION - MULTI-WAVE SCALPING 🌊🌊🌊")
    print(f"{'═'*80}")
    
    print(f"\n📋 CONFIGURATION:")
    print(f"   Capacité:        {config.capacity_kwh} kWh")
    print(f"   Puissance max:   {config.max_power_kw} kW")
    print(f"   Efficacité:      {config.efficiency:.1%}")
    print(f"   SOC Range:       {config.soc_min:.0%} - {config.soc_max:.0%}")
    print(f"   Capacité utile:  {config.usable_capacity_kwh:.0f} kWh")
    print(f"   Max cycles/jour: {config.max_cycles_per_day}")
    print(f"   Min spread:      {config.min_spread_eur} €/MWh")
    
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
        'total_trades': 0,
        'total_revenue': 0.0,
        'total_cycles': 0.0,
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
        power, soc, revenue, analysis = optimize_multi_wave(
            prices, soc_init, config, verbose=verbose
        )
        
        # Update SOC for next day
        soc_init = soc[-1]
        
        # Stats
        n_trades = len(analysis.get('trades', []))
        stats['total_trades'] += n_trades
        stats['total_revenue'] += revenue
        stats['total_cycles'] += analysis.get('cycles', 0)
        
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
            'n_trades': n_trades,
            'spread': analysis.get('spread', 0),
            'cycles': analysis.get('cycles', 0),
            'final_soc': soc[-1],
            'price_min': prices.min(),
            'price_max': prices.max(),
            'opportunities': analysis.get('opportunities_found', 0),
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
    
    print(f"\n📊 Trades par jour:")
    trade_dist = daily_df['n_trades'].value_counts().sort_index()
    for n_trades, count in trade_dist.items():
        print(f"   {n_trades} trade(s): {count} jours")
    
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
        
        # Multi-wave parameters
        min_spread_eur=5.0,        # Trade if spread >= 5€
        max_cycles_per_day=4.0,    # Max 4 cycles per day
        smoothing_window=4,        # Smooth prices to reduce noise
    )
    
    results_df, daily_df = process_data_multi_wave(
        file_path,
        output_dir,
        config,
        verbose=False
    )
    
    # Save
    results_df.to_csv(f"{output_dir}/battery_schedule_multiwave.csv", index=False)
    daily_df.to_csv(f"{output_dir}/battery_daily_summary_multiwave.csv", index=False)
    
    # Summary
    print(f"\n{'═'*80}")
    print("RÉSUMÉ FINAL 🌊🌊🌊")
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
        print(f"   {year}: €{year_rev:,.2f} ({year_days} jours)")
    
    print(f"\n🔋 CYCLES:")
    print(f"   Cycles totaux:   {daily_df['cycles'].sum():,.2f}")
    print(f"   Cycles/jour:     {daily_df['cycles'].mean():.3f}")
    
    print(f"\n📈 TRADES:")
    print(f"   Total trades:    {daily_df['n_trades'].sum():,}")
    print(f"   Moyenne/jour:    {daily_df['n_trades'].mean():.2f}")
    
    print(f"\n📈 SPREADS DE PRIX:")
    print(f"   Spread moyen:    {daily_df['spread'].mean():.2f} €/MWh")
    print(f"   Spread max:      {daily_df['spread'].max():.2f} €/MWh")
    
    print(f"\n🏆 TOP 10 MEILLEURS JOURS:")
    top10 = daily_df.nlargest(10, 'revenue')[['date', 'revenue', 'spread', 'n_trades', 'cycles']]
    print(top10.to_string(index=False))
    
    print(f"\n📁 FICHIERS:")
    print(f"   - {output_dir}/battery_schedule_multiwave.csv")
    print(f"   - {output_dir}/battery_daily_summary_multiwave.csv")
    
    print(f"\n{'═'*80}")
    print("✅ MULTI-WAVE SCALPING COMPLETE!")
    print(f"{'═'*80}")
