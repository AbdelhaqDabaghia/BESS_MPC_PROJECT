import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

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

DEFAULT_CONFIG = BatteryConfig()

# ════════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS (From battery_optimizer_realistic.py)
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


def optimize_multi_cycle(
    prices: np.ndarray,
    soc_init: float,
    config: BatteryConfig = DEFAULT_CONFIG,
    verbose: bool = False
) -> Tuple[np.ndarray, np.ndarray, float, float, Dict]:
    """
    Optimisation multi-cycles avec respect des contraintes temporelles.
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
    
    # Sélectionner les meilleures non-chevauchantes
    selected_cycles = select_non_overlapping_cycles(
        opportunities, 
        max_cycles=int(config.max_cycles_per_day)
    )
    
    # Exécuter les cycles
    total_revenue = 0.0
    total_cycles = 0.0
    executed_cycles = []
    
    for cycle_opp in selected_cycles:
        
        # ─────────────────────────────────────────────────────────────────────
        # PHASE 1: CHARGE
        # ─────────────────────────────────────────────────────────────────────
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
# WRAPPER CLASS FOR APP2.PY
# ════════════════════════════════════════════════════════════════════════════════

class BESSOptimizerMultiCycle:
    """
    Wrapper pour l'optimiseur Multi-Cycle compatible avec APP2.PY
    """
    def __init__(self,
                 capacity_kwh: float = 900.0,
                 max_power_kw: float = 900.0,
                 efficiency: float = 0.94,
                 max_cycles: int = 4):
        
        self.config = BatteryConfig(
            capacity_kwh=capacity_kwh,
            max_power_kw=max_power_kw,
            efficiency=efficiency,
            max_cycles_per_day=float(max_cycles)
        )
        print(f"[INIT] BESSOptimizerMultiCycle initialized with {max_cycles} cycles max")

    def optimize(self, price_forecast: np.ndarray, soc_init: float = 0.5, **kwargs) -> Dict:
        """
        Exécute l'optimisation pour une journée.
        
        Args:
            price_forecast (np.array): Prix horaires ou 15min
            soc_init (float): SOC initial (0-1)
            
        Returns:
            Dict avec 'power', 'soc', 'revenue'
        """
        # Ensure numpy array
        prices = np.array(price_forecast, dtype=float)
        
        # Run optimization
        power, soc, revenue, cycles, analysis = optimize_multi_cycle(
            prices, soc_init, self.config
        )
        
        # Return format expected by APP2.PY
        return {
            'power': power,
            'soc': soc, # en kWh
            'revenue': revenue,
            'cycles': cycles,
            'success': True,
            'analysis': analysis
        }
