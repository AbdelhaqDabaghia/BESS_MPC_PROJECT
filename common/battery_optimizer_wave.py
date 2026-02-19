#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
BATTERY DAY-AHEAD OPTIMIZATION - "RIDE THE WAVE" STRATEGY
═══════════════════════════════════════════════════════════════════════════════

Strategy:
1. Identify LOW price zone (charge zone) and HIGH price zone (discharge zone)
2. Calculate optimal power = Usable_Capacity / Zone_Duration
3. Stay active during the ENTIRE zone to capture the FULL movement
4. Respect all battery constraints (SOC, power, efficiency)

Author: BESS MPC Project
Version: 3.0 - Ride The Wave
═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, List
import os


# ════════════════════════════════════════════════════════════════════════════════
# BATTERY CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════

@dataclass
class BatteryConfig:
    """Battery configuration parameters"""
    max_power_kw: float = 900.0       # P_max (kW)
    capacity_kwh: float = 900.0       # E_max (kWh)
    soc_min: float = 0.20             # 20%
    soc_max: float = 0.80             # 80%
    efficiency: float = 0.94          # Round-trip efficiency η²
    initial_soc: float = 0.50         # Default initial SOC (50%)
    timesteps_per_day: int = 96       # 15-min intervals
    dt_hours: float = 0.25            # 15 min = 0.25 h
    
    # Strategy parameters
    price_percentile_low: float = 25.0   # Bottom 25% = low price zone
    price_percentile_high: float = 75.0  # Top 25% = high price zone
    min_zone_duration: int = 4           # Minimum 4 timesteps (1h) for a zone
    min_spread_eur: float = 10.0         # Minimum 10€/MWh spread to trade
    
    @property
    def usable_capacity_kwh(self) -> float:
        """Usable capacity between SOC_min and SOC_max"""
        return self.capacity_kwh * (self.soc_max - self.soc_min)
    
    @property
    def one_way_efficiency(self) -> float:
        return np.sqrt(self.efficiency)


DEFAULT_CONFIG = BatteryConfig()


# ════════════════════════════════════════════════════════════════════════════════
# ZONE DETECTION
# ════════════════════════════════════════════════════════════════════════════════

def find_price_zones(
    prices: np.ndarray, 
    config: BatteryConfig
) -> Dict:
    """
    Find the best LOW and HIGH price zones in the day.
    
    A zone is a contiguous period of low/high prices where we should
    charge/discharge continuously.
    
    Returns:
        Dict with 'low_zone' and 'high_zone' info
    """
    n = len(prices)
    
    # Calculate thresholds
    price_low_threshold = np.percentile(prices, config.price_percentile_low)
    price_high_threshold = np.percentile(prices, config.price_percentile_high)
    
    # Find all low and high timesteps
    is_low = prices <= price_low_threshold
    is_high = prices >= price_high_threshold
    
    # Find contiguous zones
    def find_contiguous_zones(mask: np.ndarray) -> List[Tuple[int, int]]:
        """Find start/end of contiguous True regions"""
        zones = []
        in_zone = False
        start = 0
        
        for i in range(len(mask)):
            if mask[i] and not in_zone:
                start = i
                in_zone = True
            elif not mask[i] and in_zone:
                zones.append((start, i - 1))
                in_zone = False
        
        if in_zone:
            zones.append((start, len(mask) - 1))
        
        return zones
    
    low_zones = find_contiguous_zones(is_low)
    high_zones = find_contiguous_zones(is_high)
    
    # Find the BEST low zone (lowest average price, sufficient duration)
    best_low_zone = None
    best_low_avg = float('inf')
    
    for start, end in low_zones:
        duration = end - start + 1
        if duration >= config.min_zone_duration:
            avg_price = np.mean(prices[start:end+1])
            if avg_price < best_low_avg:
                best_low_avg = avg_price
                best_low_zone = {
                    'start': start,
                    'end': end,
                    'duration': duration,
                    'avg_price': avg_price,
                    'min_price': np.min(prices[start:end+1]),
                }
    
    # Find the BEST high zone (highest average price, sufficient duration)
    best_high_zone = None
    best_high_avg = float('-inf')
    
    for start, end in high_zones:
        duration = end - start + 1
        if duration >= config.min_zone_duration:
            avg_price = np.mean(prices[start:end+1])
            if avg_price > best_high_avg:
                best_high_avg = avg_price
                best_high_zone = {
                    'start': start,
                    'end': end,
                    'duration': duration,
                    'avg_price': avg_price,
                    'max_price': np.max(prices[start:end+1]),
                }
    
    # If no zones found with min duration, use single best points
    if best_low_zone is None:
        min_idx = int(np.argmin(prices))
        best_low_zone = {
            'start': min_idx,
            'end': min_idx,
            'duration': 1,
            'avg_price': prices[min_idx],
            'min_price': prices[min_idx],
        }
    
    if best_high_zone is None:
        max_idx = int(np.argmax(prices))
        best_high_zone = {
            'start': max_idx,
            'end': max_idx,
            'duration': 1,
            'avg_price': prices[max_idx],
            'max_price': prices[max_idx],
        }
    
    # Calculate spread
    spread = best_high_zone['avg_price'] - best_low_zone['avg_price']
    
    # Determine order (which zone comes first)
    low_first = best_low_zone['start'] < best_high_zone['start']
    
    return {
        'low_zone': best_low_zone,
        'high_zone': best_high_zone,
        'spread': spread,
        'low_first': low_first,
        'price_low_threshold': price_low_threshold,
        'price_high_threshold': price_high_threshold,
    }


# ════════════════════════════════════════════════════════════════════════════════
# RIDE THE WAVE OPTIMIZER
# ════════════════════════════════════════════════════════════════════════════════

def optimize_ride_the_wave(
    prices: np.ndarray,
    soc_init: float = 0.5,
    config: BatteryConfig = DEFAULT_CONFIG,
    verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, float, Dict]:
    """
    Optimize using "Ride The Wave" strategy.
    
    FIXED VERSION: Proper sequential SOC propagation.
    """
    n = len(prices)
    eta = config.one_way_efficiency
    dt = config.dt_hours
    C = config.capacity_kwh
    P_max = config.max_power_kw
    soc_min_kwh = config.soc_min * C
    soc_max_kwh = config.soc_max * C
    
    # Initialize outputs
    power = np.zeros(n)
    soc = np.zeros(n + 1)
    soc[0] = soc_init * C  # Convert to kWh
    
    # Find zones
    zones = find_price_zones(prices, config)
    low_zone = zones['low_zone']
    high_zone = zones['high_zone']
    spread = zones['spread']
    
    analysis = {
        'zones': zones,
        'spread': spread,
        'action': 'IDLE',
        'charge_zone': None,
        'discharge_zone': None,
    }
    
    # Check if spread is profitable
    # For negative prices, use absolute spread threshold
    min_profitable_spread = max(5.0, abs(low_zone['avg_price']) * (1 / config.efficiency - 1))
    
    if spread < config.min_spread_eur or spread < min_profitable_spread:
        # Not profitable - stay IDLE
        for t in range(n):
            soc[t + 1] = soc[t]
        analysis['action'] = 'IDLE'
        analysis['reason'] = f"Spread {spread:.1f}€ insufficient"
        return power, soc / C, 0.0, analysis
    
    # ─────────────────────────────────────────────────────────────────────────
    # DETERMINE ACTION ZONES
    # ─────────────────────────────────────────────────────────────────────────
    
    # Create action map: what to do at each timestep
    # 0 = idle, 1 = charge, 2 = discharge
    action_map = np.zeros(n, dtype=int)
    
    low_start = low_zone['start']
    low_end = low_zone['end']
    high_start = high_zone['start']
    high_end = high_zone['end']
    
    # Check for overlapping zones (shouldn't happen but be safe)
    if low_start <= high_end and high_start <= low_end:
        # Zones overlap - use only the extreme points
        min_idx = int(np.argmin(prices))
        max_idx = int(np.argmax(prices))
        
        if min_idx < max_idx:
            action_map[min_idx] = 1  # Charge
            action_map[max_idx] = 2  # Discharge
        else:
            action_map[max_idx] = 2  # Discharge first
            action_map[min_idx] = 1  # Charge later
        
        low_start = low_end = min_idx
        high_start = high_end = max_idx
    else:
        # Mark zones
        for t in range(low_start, low_end + 1):
            action_map[t] = 1  # Charge
        for t in range(high_start, high_end + 1):
            action_map[t] = 2  # Discharge
    
    # Determine order
    low_first = low_start < high_start
    analysis['action'] = 'LOW_FIRST' if low_first else 'HIGH_FIRST'
    
    # ─────────────────────────────────────────────────────────────────────────
    # CALCULATE OPTIMAL POWER FOR EACH ZONE
    # ─────────────────────────────────────────────────────────────────────────
    
    if low_first:
        # CHARGE FIRST: Calculate power to fill during charge zone
        room_to_charge = soc_max_kwh - soc[0]
        charge_duration_h = (low_end - low_start + 1) * dt
        
        if room_to_charge > 0 and charge_duration_h > 0:
            # Energy needed / (duration * efficiency)
            charge_power = min(room_to_charge / (charge_duration_h * eta), P_max)
        else:
            charge_power = 0
        
        # Simulate charge to get SOC at discharge start
        temp_soc = soc[0]
        for t in range(low_start, low_end + 1):
            energy_in = charge_power * dt * eta
            temp_soc = min(temp_soc + energy_in, soc_max_kwh)
        
        # DISCHARGE: Calculate power based on available energy
        available_to_discharge = temp_soc - soc_min_kwh
        discharge_duration_h = (high_end - high_start + 1) * dt
        
        if available_to_discharge > 0 and discharge_duration_h > 0:
            # Energy available * efficiency / duration
            discharge_power = min(available_to_discharge * eta / discharge_duration_h, P_max)
        else:
            discharge_power = 0
    else:
        # DISCHARGE FIRST
        available_to_discharge = soc[0] - soc_min_kwh
        discharge_duration_h = (high_end - high_start + 1) * dt
        
        if available_to_discharge > 0 and discharge_duration_h > 0:
            discharge_power = min(available_to_discharge * eta / discharge_duration_h, P_max)
        else:
            discharge_power = 0
        
        # Simulate discharge to get SOC at charge start
        temp_soc = soc[0]
        for t in range(high_start, high_end + 1):
            energy_out = discharge_power * dt / eta
            temp_soc = max(temp_soc - energy_out, soc_min_kwh)
        
        # CHARGE: Calculate power based on available room
        room_to_charge = soc_max_kwh - temp_soc
        charge_duration_h = (low_end - low_start + 1) * dt
        
        if room_to_charge > 0 and charge_duration_h > 0:
            charge_power = min(room_to_charge / (charge_duration_h * eta), P_max)
        else:
            charge_power = 0
    
    # ─────────────────────────────────────────────────────────────────────────
    # EXECUTE: Process all timesteps sequentially
    # ─────────────────────────────────────────────────────────────────────────
    
    for t in range(n):
        current_soc = soc[t]
        
        if action_map[t] == 1:  # CHARGE
            if current_soc < soc_max_kwh and charge_power > 0:
                energy_in = charge_power * dt * eta
                new_soc = current_soc + energy_in
                
                # Clip to max
                if new_soc > soc_max_kwh:
                    energy_in = soc_max_kwh - current_soc
                    new_soc = soc_max_kwh
                    actual_power = energy_in / (dt * eta) if dt * eta > 0 else 0
                else:
                    actual_power = charge_power
                
                power[t] = -actual_power  # Negative = charge (buying)
                soc[t + 1] = new_soc
            else:
                soc[t + 1] = current_soc
                
        elif action_map[t] == 2:  # DISCHARGE
            if current_soc > soc_min_kwh and discharge_power > 0:
                energy_out = discharge_power * dt / eta
                new_soc = current_soc - energy_out
                
                # Clip to min
                if new_soc < soc_min_kwh:
                    energy_out = current_soc - soc_min_kwh
                    new_soc = soc_min_kwh
                    actual_power = energy_out * eta / dt if dt > 0 else 0
                else:
                    actual_power = discharge_power
                
                power[t] = actual_power  # Positive = discharge (selling)
                soc[t + 1] = new_soc
            else:
                soc[t + 1] = current_soc
                
        else:  # IDLE
            soc[t + 1] = current_soc
    
    # ─────────────────────────────────────────────────────────────────────────
    # CALCULATE METRICS
    # ─────────────────────────────────────────────────────────────────────────
    
    # Revenue = Σ power × price × dt / 1000 (convert to €)
    revenue = np.sum(power * prices * dt / 1000)
    
    # Cycles
    energy_cycled = np.sum(np.abs(power)) * dt
    cycles = energy_cycled / (2 * config.usable_capacity_kwh)
    
    # Convert SOC to fraction
    soc_fraction = soc / C
    
    analysis['revenue'] = revenue
    analysis['cycles'] = cycles
    analysis['final_soc'] = soc_fraction[-1]
    analysis['charge_power'] = charge_power
    analysis['discharge_power'] = discharge_power
    analysis['charge_zone'] = {'start': low_start, 'end': low_end, 'power_kw': charge_power}
    analysis['discharge_zone'] = {'start': high_start, 'end': high_end, 'power_kw': discharge_power}
    
    return power, soc_fraction, revenue, analysis


# ════════════════════════════════════════════════════════════════════════════════
# PROCESS DATA
# ════════════════════════════════════════════════════════════════════════════════

def process_data_ride_wave(
    file_path: str,
    output_dir: str,
    config: BatteryConfig = DEFAULT_CONFIG,
    verbose: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Process price data using Ride The Wave strategy.
    """
    
    print(f"\n{'═'*80}")
    print("BATTERY OPTIMIZATION - RIDE THE WAVE STRATEGY 🌊")
    print(f"{'═'*80}")
    
    print(f"\n📋 CONFIGURATION:")
    print(f"   Capacité:        {config.capacity_kwh} kWh")
    print(f"   Puissance max:   {config.max_power_kw} kW")
    print(f"   Efficacité:      {config.efficiency:.1%}")
    print(f"   SOC Range:       {config.soc_min:.0%} - {config.soc_max:.0%}")
    print(f"   Capacité utile:  {config.usable_capacity_kwh:.0f} kWh")
    print(f"   Zone prix bas:   < percentile {config.price_percentile_low}")
    print(f"   Zone prix haut:  > percentile {config.price_percentile_high}")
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
        'idle_days': 0,
        'low_first_days': 0,
        'high_first_days': 0,
        'total_revenue': 0.0,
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
        power, soc, revenue, analysis = optimize_ride_the_wave(
            prices, soc_init, config, verbose=verbose
        )
        
        # Update SOC for next day
        soc_init = soc[-1]
        
        # Stats
        if analysis['action'] == 'IDLE':
            stats['idle_days'] += 1
        elif analysis['action'] == 'LOW_FIRST':
            stats['low_first_days'] += 1
        else:
            stats['high_first_days'] += 1
        stats['total_revenue'] += revenue
        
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
            'strategy': analysis['action'],
            'spread': analysis['spread'],
            'cycles': analysis.get('cycles', 0),
            'final_soc': soc[-1],
            'price_min': prices.min(),
            'price_max': prices.max(),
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
    
    print(f"\n📊 Stratégie par jour:")
    print(f"   IDLE (pas de trade):    {stats['idle_days']} jours")
    print(f"   LOW_FIRST (normal):     {stats['low_first_days']} jours")
    print(f"   HIGH_FIRST (inversé):   {stats['high_first_days']} jours")
    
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


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════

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
        
        # Zone detection
        price_percentile_low=25.0,    # Bottom 25% = charge zone
        price_percentile_high=75.0,   # Top 25% = discharge zone
        min_zone_duration=4,          # Minimum 1 hour
        min_spread_eur=10.0,          # Minimum 10€ spread
    )
    
    results_df, daily_df = process_data_ride_wave(
        file_path,
        output_dir,
        config,
        verbose=False
    )
    
    # Save
    results_df.to_csv(f"{output_dir}/battery_schedule_wave.csv", index=False)
    daily_df.to_csv(f"{output_dir}/battery_daily_summary_wave.csv", index=False)
    
    # Summary
    print(f"\n{'═'*80}")
    print("RÉSUMÉ FINAL 🌊")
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
    
    print(f"\n📈 SPREADS DE PRIX:")
    print(f"   Spread moyen:    {daily_df['spread'].mean():.2f} €/MWh")
    print(f"   Spread max:      {daily_df['spread'].max():.2f} €/MWh")
    
    print(f"\n🏆 TOP 10 MEILLEURS JOURS:")
    top10 = daily_df.nlargest(10, 'revenue')[['date', 'revenue', 'spread', 'strategy', 'cycles']]
    print(top10.to_string(index=False))
    
    print(f"\n📁 FICHIERS:")
    print(f"   - {output_dir}/battery_schedule_wave.csv")
    print(f"   - {output_dir}/battery_daily_summary_wave.csv")
    
    print(f"\n{'═'*80}")
    print("✅ RIDE THE WAVE COMPLETE!")
    print(f"{'═'*80}")
