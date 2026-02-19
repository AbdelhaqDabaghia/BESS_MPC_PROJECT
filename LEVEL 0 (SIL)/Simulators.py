# ═══════════════════════════════════════════════════════════════════════════════
# LEVEL 0: Software-in-the-Loop (SIL)
# FICHIER: level0_sil/simulators.py
# DESCRIPTION: Simulateurs pour batterie et grid
# ═══════════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

try:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from common.data_sources import PriceDataLoader
    HAS_PRICE_LOADER = True
except:
    HAS_PRICE_LOADER = False
    print("[WARNING] PriceDataLoader not available, using synthetic prices")


# ═══════════════════════════════════════════════════════════════════════════════
#                          BATTERY SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════

class BatterySimulator:
    """
    Simulateur de batterie avec modèle physique simple.
    
    Paramètres:
        capacity: Capacité énergétique (kWh)
        max_power: Puissance max charge/décharge (kW)
        efficiency_charge: Efficacité charge (0-1)
        efficiency_discharge: Efficacité décharge (0-1)
        degradation_rate: Taux de dégradation par cycle
    """
    
    def __init__(self,
                 capacity: float = 100,
                 max_power: float = 50,
                 efficiency_charge: float = 0.95,
                 efficiency_discharge: float = 0.95,
                 degradation_rate: float = 0.00001):
        
        self.capacity = capacity
        self.max_power = max_power
        self.eta_c = efficiency_charge
        self.eta_d = efficiency_discharge
        self.degradation_rate = degradation_rate
        
        # État
        self.soc = 0.5
        self.energy_in = 0
        self.energy_out = 0
        self.health = 1.0
        self.temperature = 25.0
        
        # Historique
        self.history = {
            'soc': [],
            'power': [],
            'energy_in': [],
            'energy_out': [],
            'health': []
        }
    
    def reset(self, soc_init: float = 0.5):
        """Reset la batterie à l'état initial."""
        self.soc = np.clip(soc_init, 0, 1)
        self.energy_in = 0
        self.energy_out = 0
        self.health = 1.0
        self.temperature = 25.0
        
        self.history = {
            'soc': [],
            'power': [],
            'energy_in': [],
            'energy_out': [],
            'health': []
        }
    
    def step(self, power_requested: float, dt: float = 0.25) -> Tuple[float, Dict]:
        """
        Exécute un pas de simulation.
        
        Args:
            power_requested: Puissance demandée (kW)
                           >0 = décharge, <0 = charge
            dt: Pas de temps (heures)
        
        Returns:
            power_actual: Puissance réelle appliquée
            info: Dictionnaire avec état
        """
        
        # Limiter par puissance max
        power = np.clip(power_requested, -self.max_power, self.max_power)
        
        if power < 0:  # CHARGE
            # Énergie maximale qu'on peut stocker
            max_energy = (1 - self.soc) * self.capacity
            
            # Énergie effectivement stockée (avec efficacité)
            energy_stored = min(-power * dt * self.eta_c, max_energy)
            
            # Puissance réelle de charge
            power_actual = -energy_stored / dt / self.eta_c
            
            # Mise à jour SOC
            self.soc += energy_stored / self.capacity
            self.energy_in += abs(energy_stored)
            
        else:  # DÉCHARGE
            # Énergie maximale qu'on peut extraire
            max_energy = self.soc * self.capacity
            
            # Énergie effectivement extraite (avec efficacité)
            energy_extracted = min(power * dt / self.eta_d, max_energy)
            
            # Puissance réelle de décharge
            power_actual = energy_extracted / dt * self.eta_d
            
            # Mise à jour SOC
            self.soc -= energy_extracted / self.capacity
            self.energy_out += abs(energy_extracted)
        
        # Contraintes SOC
        self.soc = np.clip(self.soc, 0, 1)
        
        # Dégradation
        cycle_fraction = abs(power_actual) * dt / (2 * self.capacity)
        self.health -= cycle_fraction * self.degradation_rate
        self.health = max(0, self.health)
        
        # Température (modèle simplifié)
        self.temperature += abs(power_actual) * 0.001 * dt
        self.temperature = 25 + (self.temperature - 25) * 0.9  # Refroidissement
        
        # Historique
        self.history['soc'].append(self.soc)
        self.history['power'].append(power_actual)
        self.history['energy_in'].append(self.energy_in)
        self.history['energy_out'].append(self.energy_out)
        self.history['health'].append(self.health)
        
        info = {
            'soc': self.soc,
            'health': self.health,
            'temperature': self.temperature,
            'energy_in': self.energy_in,
            'energy_out': self.energy_out
        }
        
        return power_actual, info
    
    def get_soc_true(self) -> float:
        """Retourne le SOC réel."""
        return self.soc
    
    def get_state(self) -> Dict:
        """Retourne l'état complet."""
        cycle_count = (self.energy_in + self.energy_out) / (2 * self.capacity)
        
        return {
            'soc': self.soc,
            'health': self.health,
            'temperature': self.temperature,
            'cycle_count': cycle_count,
            'energy_in': self.energy_in,
            'energy_out': self.energy_out,
            'capacity_remaining': self.capacity * self.health
        }
    
    def get_constraints(self) -> Dict:
        """Retourne les contraintes actuelles."""
        
        # Puissance de charge maximale (fonction du SOC)
        if self.soc >= 0.95:
            max_charge = 0
        elif self.soc >= 0.85:
            max_charge = self.max_power * (0.95 - self.soc) / 0.10
        else:
            max_charge = self.max_power
        
        # Puissance de décharge maximale (fonction du SOC)
        if self.soc <= 0.05:
            max_discharge = 0
        elif self.soc <= 0.15:
            max_discharge = self.max_power * (self.soc - 0.05) / 0.10
        else:
            max_discharge = self.max_power
        
        return {
            'max_charge_kw': max_charge,
            'max_discharge_kw': max_discharge,
            'soc_min': 0.05,
            'soc_max': 0.95
        }


# ═══════════════════════════════════════════════════════════════════════════════
#                          GRID SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════

class GridSimulator:
    """
    Simulateur de grille électrique.
    
    Gère:
    - Prix électricité (DA et ID)
    - Contraintes réseau
    - Revenue tracking
    """
    
    def __init__(self, zone: str = 'DE_LU'):
        
        self.zone = zone
        
        # Prix
        self.prices_DA = None
        self.prices_ID = None
        self.dates = []
        self.n_steps = 0
        
        # État
        self.current_step = 0
        self.total_revenue = 0
        
        # Historique
        self.history = {
            'time': [],
            'price_DA': [],
            'price_ID': [],
            'power': [],
            'revenue': [],
            'cumulative_revenue': []
        }
    
    def load_prices(self, n_days: int = 7):
        """Charge les prix réels ou synthétiques."""
        
        if HAS_PRICE_LOADER:
            loader = PriceDataLoader()
            result = loader.load_all_prices(self.zone, n_days)
            
            # Traiter DA
            df_da = result['day_ahead']
            df_da['date'] = df_da['timestamp'].dt.date
            self.dates = sorted(df_da['date'].unique())
            
            prices_by_day = {}
            for date in self.dates:
                day_data = df_da[df_da['date'] == date]['price'].values
                if len(day_data) == 24:
                    prices_by_day[date] = np.repeat(day_data, 4)
                elif len(day_data) >= 96:
                    prices_by_day[date] = day_data[:96]
                else:
                    x_old = np.linspace(0, 1, len(day_data))
                    x_new = np.linspace(0, 1, 96)
                    prices_by_day[date] = np.interp(x_new, x_old, day_data)
            
            self.prices_DA = np.concatenate([prices_by_day[d] for d in self.dates])
            
            # Traiter ID
            if isinstance(result['intraday'], pd.DataFrame) and len(result['intraday']) > 0:
                df_id = result['intraday']
                df_id['date'] = df_id['timestamp'].dt.date
                
                prices_id_by_day = {}
                for date in self.dates:
                    if date in df_id['date'].values:
                        day_id = df_id[df_id['date'] == date]['price'].values
                        if len(day_id) == 24:
                            prices_id_by_day[date] = np.repeat(day_id, 4)
                        else:
                            x_old = np.linspace(0, 1, len(day_id))
                            x_new = np.linspace(0, 1, 96)
                            prices_id_by_day[date] = np.interp(x_new, x_old, day_id)
                    else:
                        prices_id_by_day[date] = prices_by_day[date]
                
                self.prices_ID = np.concatenate([prices_id_by_day[d] for d in self.dates])
            else:
                # Simuler ID
                self.prices_ID = self._simulate_intraday(self.prices_DA)
            
        else:
            # Générer synthétique
            self.prices_DA, self.prices_ID = self._generate_synthetic(n_days)
            self.dates = [datetime.now().date() + timedelta(days=i) for i in range(n_days)]
        
        # Aligner longueurs
        min_len = min(len(self.prices_DA), len(self.prices_ID))
        self.prices_DA = self.prices_DA[:min_len]
        self.prices_ID = self.prices_ID[:min_len]
        
        self.n_steps = len(self.prices_DA)
    
    def _simulate_intraday(self, prices_da: np.ndarray) -> np.ndarray:
        """Simule prix Intraday à partir de DA."""
        
        np.random.seed(42)
        n = len(prices_da)
        
        # Processus Ornstein-Uhlenbeck
        deviation = np.zeros(n)
        volatility = 0.08
        mean_rev = 0.15
        
        for t in range(1, n):
            deviation[t] = (1 - mean_rev) * deviation[t-1] + \
                          volatility * prices_da[t] * np.random.randn()
        
        prices_id = prices_da + deviation
        return np.clip(prices_id, 10, 1000)
    
    def _generate_synthetic(self, n_days: int) -> Tuple[np.ndarray, np.ndarray]:
        """Génère prix synthétiques."""
        
        t = np.arange(n_days * 96)
        hour = (t % 96) / 4
        
        base = 80
        prices_da = (base + 
                     40 * np.sin(2*np.pi*(hour-6)/24) + 
                     30 * np.exp(-((hour-8)**2)/4) + 
                     50 * np.exp(-((hour-19)**2)/6) + 
                     np.random.randn(len(t)) * 8)
        prices_da = np.clip(prices_da, 20, 300)
        
        prices_id = prices_da + np.random.randn(len(t)) * 12 + 5 * np.sin(2*np.pi*t/24)
        prices_id = np.clip(prices_id, 15, 320)
        
        return prices_da, prices_id
    
    def reset(self):
        """Reset le simulateur."""
        self.current_step = 0
        self.total_revenue = 0
        
        self.history = {
            'time': [],
            'price_DA': [],
            'price_ID': [],
            'power': [],
            'revenue': [],
            'cumulative_revenue': []
        }
    
    def get_state(self) -> Dict:
        """Retourne l'état actuel."""
        
        if self.current_step >= self.n_steps:
            return None
        
        # Prix restants
        prices_DA_remaining = self.prices_DA[self.current_step:].tolist()
        prices_ID_remaining = self.prices_ID[self.current_step:].tolist()
        
        return {
            'time': self.current_step,
            'timestep': self.current_step * 0.25,  # heures
            'price_DA': float(self.prices_DA[self.current_step]),
            'price_ID': float(self.prices_ID[self.current_step]),
            'prices_DA_remaining': prices_DA_remaining,
            'prices_ID_remaining': prices_ID_remaining
        }
    
    def apply_action(self, power: float, dt: float = 0.25) -> Dict:
        """
        Applique une action et calcule le revenue.
        
        Args:
            power: Puissance (kW)
            dt: Pas de temps (heures)
        
        Returns:
            Dict avec revenue et info
        """
        
        if self.current_step >= self.n_steps:
            return {'revenue': 0, 'done': True}
        
        # Prix d'exécution (Intraday)
        price_exec = self.prices_ID[self.current_step]
        
        # Revenue (power > 0 = vente, power < 0 = achat)
        revenue = power * price_exec * dt / 1000  # kW × €/MWh × h = €
        
        self.total_revenue += revenue
        
        # Historique
        self.history['time'].append(self.current_step)
        self.history['price_DA'].append(self.prices_DA[self.current_step])
        self.history['price_ID'].append(self.prices_ID[self.current_step])
        self.history['power'].append(power)
        self.history['revenue'].append(revenue)
        self.history['cumulative_revenue'].append(self.total_revenue)
        
        self.current_step += 1
        
        return {
            'revenue': revenue,
            'cumulative_revenue': self.total_revenue,
            'done': self.current_step >= self.n_steps
        }
    
    def get_summary(self) -> Dict:
        """Retourne résumé de la simulation."""
        
        return {
            'total_revenue': self.total_revenue,
            'n_steps': self.current_step,
            'price_DA_mean': np.mean(self.prices_DA[:self.current_step]),
            'price_ID_mean': np.mean(self.prices_ID[:self.current_step]),
            'spread_mean': np.mean(
                self.prices_ID[:self.current_step] - 
                self.prices_DA[:self.current_step]
            )
        }