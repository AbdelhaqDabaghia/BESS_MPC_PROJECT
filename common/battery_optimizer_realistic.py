#!/usr/bin/env python3
"""
═══════════════════════════════════════════════════════════════════════════════
BATTERY OPTIMIZER - MULTI-CYCLE TIME-AWARE STRATEGY
═══════════════════════════════════════════════════════════════════════════════

Objectif: ~100 000 €/an (~300 €/jour) avec max 4 cycles/jour

Stratégie:
1. Identifier TOUTES les paires (charge_window, discharge_window) rentables
2. Filtrer: charge doit finir AVANT que discharge commence
3. Sélectionner les meilleures paires non-chevauchantes
4. Exécuter jusqu'à 4 cycles par jour

═══════════════════════════════════════════════════════════════════════════════
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict, List, Optional
from datetime import datetime
import json
import os


# ════════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════════════════════

@dataclass
class BatteryConfig:
    max_power_kw: float = 900.0
    capacity_kwh: float = 900.0
    soc_min: float = 0.20
    soc_max: float = 0.80
    efficiency: float = 0.94
    initial_soc: float = 0.50
    timesteps_per_day: int = 96
    dt_hours: float = 0.25
    max_cycles_per_day: float = 4.0
    min_spread_eur: float = 8.0  # Spread minimum rentable (~6.4% efficiency loss + marge)
    
    @property
    def usable_capacity_kwh(self) -> float:
        return self.capacity_kwh * (self.soc_max - self.soc_min)
    
    @property
    def one_way_efficiency(self) -> float:
        return np.sqrt(self.efficiency)
    
    @property
    def min_profitable_spread(self) -> float:
        """Spread minimum pour être rentable après pertes d'efficacité"""
        # Prix_vente > Prix_achat / efficiency
        # Spread > Prix_achat * (1/efficiency - 1)
        # Pour prix moyen 100€, spread min ≈ 6.4€
        return self.min_spread_eur


DEFAULT_CONFIG = BatteryConfig()


# ════════════════════════════════════════════════════════════════════════════════
# CYCLE DETECTOR - Trouve les meilleures fenêtres charge/décharge
# ════════════════════════════════════════════════════════════════════════════════

@dataclass
class CycleOpportunity:
    """Représente une opportunité de cycle (charge puis décharge)"""
    charge_start: int       # Timestep début charge
    charge_end: int         # Timestep fin charge
    discharge_start: int    # Timestep début décharge
    discharge_end: int      # Timestep fin décharge
    charge_price_avg: float # Prix moyen d'achat
    discharge_price_avg: float  # Prix moyen de vente
    spread: float           # Écart de prix
    profit_estimate: float  # Profit estimé (€)
    energy_kwh: float       # Énergie cyclée


def find_price_valleys_and_peaks(prices: np.ndarray, window_size: int = 4) -> Tuple[List, List]:
    """
    Trouve les vallées (prix bas) et pics (prix hauts) dans le profil de prix.
    
    Args:
        prices: Array de 96 prix
        window_size: Taille de la fenêtre pour moyenner (4 = 1 heure)
    
    Returns:
        valleys: Liste de (start_idx, end_idx, avg_price)
        peaks: Liste de (start_idx, end_idx, avg_price)
    """
    n = len(prices)
    
    # Calculer prix moyens par fenêtre
    windows = []
    for i in range(0, n - window_size + 1, window_size // 2):  # Overlap 50%
        end = min(i + window_size, n)
        avg_price = np.mean(prices[i:end])
        windows.append((i, end, avg_price))
    
    if not windows:
        return [], []
    
    # Trier par prix
    sorted_windows = sorted(windows, key=lambda x: x[2])
    
    # Prendre les 25% plus bas comme vallées, 25% plus hauts comme pics
    n_windows = len(sorted_windows)
    n_select = max(1, n_windows // 4)
    
    valleys = sorted_windows[:n_select]
    peaks = sorted_windows[-n_select:]
    
    return valleys, peaks


def find_cycle_opportunities(
    prices: np.ndarray,
    config: BatteryConfig = DEFAULT_CONFIG
) -> List[CycleOpportunity]:
    """
    Trouve toutes les opportunités de cycle rentables pour une journée.
    
    Règle clé: charge_end < discharge_start (on doit charger AVANT de décharger)
    """
    n = len(prices)
    eta = config.one_way_efficiency
    usable_kwh = config.usable_capacity_kwh
    P_max = config.max_power_kw
    dt = config.dt_hours
    
    # Énergie par timestep à puissance max
    energy_per_ts = P_max * dt  # 225 kWh par 15 min à 900 kW
    
    # Timesteps nécessaires pour un cycle complet
    ts_for_full_cycle = int(np.ceil(usable_kwh / energy_per_ts))  # ~3 timesteps (45 min)
    
    # Trouver vallées et pics
    valleys, peaks = find_price_valleys_and_peaks(prices, window_size=ts_for_full_cycle)
    
    opportunities = []
    
    # Pour chaque combinaison vallée -> pic
    for v_start, v_end, v_price in valleys:
        for p_start, p_end, p_price in peaks:
            
            # Contrainte temporelle: charge doit finir AVANT décharge
            if v_end > p_start:
                continue
            
            # Calculer le spread
            spread = p_price - v_price
            
            # Vérifier rentabilité
            min_spread = v_price * (1 / config.efficiency - 1)
            if spread < min_spread + config.min_spread_eur:
                continue
            
            # Estimer le profit
            # Profit = Energy_out * Price_sell - Energy_in * Price_buy
            # Energy_out = Energy_stored * eta_discharge
            # Energy_stored = Energy_in * eta_charge
            energy_in = usable_kwh
            energy_stored = energy_in * eta
            energy_out = energy_stored * eta
            
            cost = energy_in * v_price / 1000  # €
            revenue = energy_out * p_price / 1000  # €
            profit = revenue - cost
            
            if profit > 0:
                opportunities.append(CycleOpportunity(
                    charge_start=v_start,
                    charge_end=v_end,
                    discharge_start=p_start,
                    discharge_end=p_end,
                    charge_price_avg=v_price,
                    discharge_price_avg=p_price,
                    spread=spread,
                    profit_estimate=profit,
                    energy_kwh=usable_kwh
                ))
    
    # Trier par profit décroissant
    opportunities.sort(key=lambda x: x.profit_estimate, reverse=True)
    
    return opportunities


def select_non_overlapping_cycles(
    opportunities: List[CycleOpportunity],
    max_cycles: int = 4
) -> List[CycleOpportunity]:
    """
    Sélectionne les meilleures opportunités non-chevauchantes.
    
    Greedy: prend la meilleure, puis la meilleure compatible, etc.
    """
    if not opportunities:
        return []
    
    selected = []
    
    for opp in opportunities:
        if len(selected) >= max_cycles:
            break
        
        # Vérifier chevauchement avec les cycles déjà sélectionnés
        overlaps = False
        for sel in selected:
            # Chevauchement si les fenêtres se touchent
            if not (opp.discharge_end <= sel.charge_start or opp.charge_start >= sel.discharge_end):
                overlaps = True
                break
        
        if not overlaps:
            selected.append(opp)
    
    # Trier par ordre temporel
    selected.sort(key=lambda x: x.charge_start)
    
    return selected


# ════════════════════════════════════════════════════════════════════════════════
# OPTIMIZER - Exécute les cycles sélectionnés
# ════════════════════════════════════════════════════════════════════════════════

def optimize_multi_cycle(
    prices: np.ndarray,
    soc_init: float,
    config: BatteryConfig = DEFAULT_CONFIG,
    verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, float, float, Dict]:
    """
    Optimisation multi-cycles avec respect des contraintes temporelles.
    
    Returns:
        power: Array de puissance (+ = décharge, - = charge)
        soc: Array de SOC
        revenue: Revenu total (€)
        cycles: Nombre de cycles
        analysis: Détails de l'analyse
    """
    n = len(prices)
    eta = config.one_way_efficiency
    dt = config.dt_hours
    P_max = config.max_power_kw
    C = config.capacity_kwh
    soc_min_kwh = config.soc_min * C
    soc_max_kwh = config.soc_max * C
    
    # Initialiser
    power = np.zeros(n)
    soc = np.zeros(n + 1)
    soc[0] = soc_init * C
    
    # Trouver les opportunités
    opportunities = find_cycle_opportunities(prices, config)
    
    if verbose:
        print(f"      Opportunités trouvées: {len(opportunities)}")
    
    # Sélectionner les meilleures non-chevauchantes
    selected_cycles = select_non_overlapping_cycles(
        opportunities, 
        max_cycles=int(config.max_cycles_per_day)
    )
    
    if verbose:
        print(f"      Cycles sélectionnés: {len(selected_cycles)}")
        for i, cyc in enumerate(selected_cycles):
            print(f"         Cycle {i+1}: t{cyc.charge_start}-{cyc.charge_end} (charge {cyc.charge_price_avg:.1f}€) "
                  f"→ t{cyc.discharge_start}-{cyc.discharge_end} (décharge {cyc.discharge_price_avg:.1f}€) "
                  f"Profit: {cyc.profit_estimate:.2f}€")
    
    # Exécuter les cycles
    total_revenue = 0.0
    total_cycles = 0.0
    executed_cycles = []
    
    for cycle_opp in selected_cycles:
        
        # ─────────────────────────────────────────────────────────────────────
        # PHASE 1: CHARGE
        # ─────────────────────────────────────────────────────────────────────
        charge_energy_needed = soc_max_kwh - soc[cycle_opp.charge_start]
        
        for t in range(cycle_opp.charge_start, min(cycle_opp.charge_end, n)):
            if soc[t] >= soc_max_kwh - 1:  # Déjà plein
                break
            
            # Énergie qu'on peut charger
            max_charge_power = min(P_max, (soc_max_kwh - soc[t]) / (eta * dt))
            charge_power = max_charge_power
            
            # Appliquer
            power[t] = -charge_power  # Négatif = charge
            energy_stored = charge_power * eta * dt
            soc[t + 1] = min(soc[t] + energy_stored, soc_max_kwh)
            
            # Coût
            cost = charge_power * dt / 1000 * prices[t]
            total_revenue -= cost
        
        # Propager SOC entre charge et décharge
        for t in range(cycle_opp.charge_end, cycle_opp.discharge_start):
            if t < n:
                soc[t + 1] = soc[t]  # Idle
        
        # ─────────────────────────────────────────────────────────────────────
        # PHASE 2: DÉCHARGE
        # ─────────────────────────────────────────────────────────────────────
        for t in range(cycle_opp.discharge_start, min(cycle_opp.discharge_end, n)):
            if soc[t] <= soc_min_kwh + 1:  # Déjà vide
                break
            
            # Énergie qu'on peut décharger
            max_discharge_power = min(P_max, (soc[t] - soc_min_kwh) * eta / dt)
            discharge_power = max_discharge_power
            
            # Appliquer
            power[t] = discharge_power  # Positif = décharge
            energy_extracted = discharge_power * dt / eta
            soc[t + 1] = max(soc[t] - energy_extracted, soc_min_kwh)
            
            # Revenu
            revenue = discharge_power * dt / 1000 * prices[t]
            total_revenue += revenue
        
        # Compter le cycle
        total_cycles += 1
        executed_cycles.append({
            'charge_start': cycle_opp.charge_start,
            'discharge_start': cycle_opp.discharge_start,
            'spread': cycle_opp.spread,
            'profit_target': cycle_opp.profit_estimate
        })
    
    # Propager SOC pour les timesteps restants (idle)
    for t in range(n):
        if soc[t + 1] == 0:  # Non encore défini
            soc[t + 1] = soc[t]
    
    # Analyse
    analysis = {
        'opportunities_found': len(opportunities),
        'cycles_executed': total_cycles,
        'executed_cycles': executed_cycles,
        'price_min': float(np.min(prices)),
        'price_max': float(np.max(prices)),
        'price_spread': float(np.max(prices) - np.min(prices)),
    }
    
    return power, soc, total_revenue, total_cycles, analysis


# ════════════════════════════════════════════════════════════════════════════════
# PROCESS DATA
# ════════════════════════════════════════════════════════════════════════════════

def process_data(
    file_path: str,
    output_dir: str,
    config: BatteryConfig = DEFAULT_CONFIG,
    verbose: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Traite toutes les données et génère les schedules optimisés.
    """
    
    print(f"\n{'═'*80}")
    print("BATTERY OPTIMIZER - MULTI-CYCLE TIME-AWARE STRATEGY")
    print(f"{'═'*80}")
    
    print(f"\n📋 CONFIGURATION:")
    print(f"   Capacité:        {config.capacity_kwh} kWh")
    print(f"   Puissance max:   {config.max_power_kw} kW")
    print(f"   Capacité utile:  {config.usable_capacity_kwh} kWh")
    print(f"   Efficacité:      {config.efficiency:.1%}")
    print(f"   Max cycles/jour: {config.max_cycles_per_day}")
    print(f"   Spread min:      {config.min_spread_eur} €/MWh")
    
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
    
    print(f"\n[OPT] Traitement de {len(dates)} jours...")
    
    total_revenue = 0.0
    total_cycles = 0.0
    
    for i, date in enumerate(dates):
        day_data = df[df['date_only'] == date]
        year = day_data['year'].iloc[0]
        
        # Resampler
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
        
        # Optimiser
        power, soc, revenue, cycles, analysis = optimize_multi_cycle(
            prices, soc_init, config, verbose=verbose
        )
        
        # MAJ SOC pour jour suivant
        soc_init = soc[-1] / config.capacity_kwh
        
        total_revenue += revenue
        total_cycles += cycles
        
        # Stocker résultats détaillés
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
                'soc': soc[t] / config.capacity_kwh,
                'energy_kwh': soc[t],
                'action': action,
            })
        
        # Résumé journalier
        daily.append({
            'date': date,
            'year': year,
            'revenue': revenue,
            'cycles': cycles,
            'opportunities': analysis['opportunities_found'],
            'price_min': analysis['price_min'],
            'price_max': analysis['price_max'],
            'price_spread': analysis['price_spread'],
            'final_soc': soc[-1] / config.capacity_kwh,
        })
        
        if (i + 1) % 100 == 0:
            avg_rev = total_revenue / (i + 1)
            avg_cyc = total_cycles / (i + 1)
            print(f"   {i+1}/{len(dates)} | Rev: €{total_revenue:,.0f} | "
                  f"Moy: €{avg_rev:.1f}/j | Cycles: {avg_cyc:.2f}/j")
    
    results_df = pd.DataFrame(results)
    daily_df = pd.DataFrame(daily)
    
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
        max_cycles_per_day=4.0,
        min_spread_eur=8.0,
    )
    
    results_df, daily_df = process_data(
        file_path, output_dir, config, verbose=False
    )
    
    # Sauvegarder
    results_df.to_csv(f"{output_dir}/battery_schedule_multicycle.csv", index=False)
    daily_df.to_csv(f"{output_dir}/battery_daily_multicycle.csv", index=False)
    
    # ═══════════════════════════════════════════════════════════════════════════
    # RÉSUMÉ
    # ═══════════════════════════════════════════════════════════════════════════
    
    print(f"\n{'═'*80}")
    print("RÉSUMÉ")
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
    print(f"   Par jour (max):  {daily_df['cycles'].max():.1f}")
    
    # Revenue par année
    print(f"\n📅 REVENUE PAR ANNÉE:")
    for year in sorted(daily_df['year'].unique()):
        year_data = daily_df[daily_df['year'] == year]
        year_rev = year_data['revenue'].sum()
        year_cyc = year_data['cycles'].mean()
        print(f"   {year}: €{year_rev:,.2f} ({len(year_data)} jours, {year_cyc:.2f} cycles/jour)")
    
    # Distribution des cycles
    print(f"\n📊 DISTRIBUTION DES CYCLES/JOUR:")
    for c in range(5):
        count = len(daily_df[daily_df['cycles'] == c])
        pct = count / len(daily_df) * 100
        print(f"   {c} cycles: {count} jours ({pct:.1f}%)")
    
    # Top 10
    print(f"\n🏆 TOP 10 MEILLEURS JOURS:")
    top10 = daily_df.nlargest(10, 'revenue')[['date', 'revenue', 'cycles', 'price_spread']]
    print(top10.to_string(index=False))
    
    print(f"\n📁 FICHIERS:")
    print(f"   - {output_dir}/battery_schedule_multicycle.csv")
    print(f"   - {output_dir}/battery_daily_multicycle.csv")
    
    # Objectif atteint?
    annual_rev = total_rev / total_years
    target = 100000
    print(f"\n{'═'*80}")
    if annual_rev >= target:
        print(f"✅ OBJECTIF ATTEINT: €{annual_rev:,.0f}/an >= €{target:,}/an")
    else:
        print(f"⚠️  OBJECTIF: €{annual_rev:,.0f}/an vs €{target:,}/an cible")
        print(f"   Écart: €{target - annual_rev:,.0f}/an")
    print(f"{'═'*80}")