# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: tests/backtest_advanced.py
# DESCRIPTION: Backtesting MPC Avancé avec toutes les améliorations
# ═══════════════════════════════════════════════════════════════════════════════

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib as plt
import numpy as np
import pandas as pd
import re
from typing import Dict
import warnings
from datetime import datetime  
warnings.filterwarnings('ignore')
import re
from typing import Dict
from common.price_forecaster_integration1 import load_price_forecaster
# ✅ IMPORTS CORRECTS
from common.optimizer_advanced import AdvancedDayAheadOptimizer  # ← DIRECT
from common.data_sources import PriceDataLoader
from common.optimizer_da_schedule import DAScheduleOptimizer
from common.mpc_intraday_penalties import IntraDayMPCController
try:
    from common.data_sources import PriceDataLoader, to_numpy_96
except ImportError:
    print("[WARNING] common.data_sources not found")

try:
    from common.simulators import BatterySimulator as OriginalBatterySimulator
    
    # Wrapper pour compatibilité
    class BatterySimulator:
        """Wrapper pour compatibilité avec différentes versions."""
        def __init__(self, battery_capacity=100, battery_power=50, 
                     efficiency_charge=0.95, efficiency_discharge=0.95, **kwargs):
            self.capacity = battery_capacity
            self.max_power = battery_power
            
            # La vraie classe utilise capacity_kwh et max_power_kw
            self._battery = OriginalBatterySimulator(
                capacity_kwh=battery_capacity,
                max_power_kw=battery_power
            )
        
        def reset(self, soc_init=0.5):
            return self._battery.reset(soc_init=soc_init)
        
        def step(self, power):
            return self._battery.step(power)
        
        def get_soc_true(self):
            return self._battery.get_soc_true()
        
        def get_state(self):
            return self._battery.get_state()
            
except (ImportError, Exception) as e:
    # BatterySimulator intégré si pas disponible ou erreur
    print(f"⚠️ Using SimpleBatterySimulator: {e}")
    BatterySimulator = None

try:
    from common.optimizer_advanced import AdvancedMPCOptimizer, RobustMPCOptimizer
    from common.mpc_controllers_advanced import (
        AdaptiveHorizonMPC, HybridRulesMPC, RobustMPCController, 
        UltimateMPCController, create_controller
    )
except ImportError:
    print("[WARNING] Advanced MPC modules not found, using basic versions")
    AdvancedMPCOptimizer = None
    RobustMPCOptimizer = None
    AdaptiveHorizonMPC = None
    HybridRulesMPC = None
    RobustMPCController = None
    UltimateMPCController = None
    create_controller = None
    
try:
    from common.metrics_advanced import (
        calculate_metrics, create_metrics_dataframe, print_metrics_report
    )
except ImportError:
    print("[WARNING] metrics_advanced not found")
    calculate_metrics = None
    create_metrics_dataframe = None
    print_metrics_report = None
    
try:
    from BESS_MPC_PROJECT.common.AdvancedDayAheadOptimizer import DayAheadOptimizer
except ImportError:
    DayAheadOptimizer = None


# ═══════════════════════════════════════════════════════════════════════════════
#                        BATTERIE INTÉGRÉE (fallback)
# ═══════════════════════════════════════════════════════════════════════════════
class RealisticDayAheadController:
    """
    Stratégie réaliste:
    1. MATIN: Créer schedule DA
    2. APRÈS-MIDI: MPC intraday avec pénalités
    """
    
    def __init__(self, capacity_kwh=900, max_power_kw=200):
        self.da_optimizer = DAScheduleOptimizer(capacity_kwh, max_power_kw)
        self.intraday_mpc = IntraDayMPCController(capacity_kwh, max_power_kw, penalty_coeff=2.0)
        self.schedule_da = None
        self.t = 0
        self.name = "Realistic_DA+MPC_Penalties"
    
    def plan(self, prices_DA: np.ndarray, soc_init: float = 0.5):
        """MATIN: Créer et LOCKER le schedule DA"""
        result = self.da_optimizer.optimize(prices_DA, soc_init=soc_init, soc_final=soc_init)
        self.schedule_da = result['schedule']
        self.intraday_mpc.set_da_schedule(self.schedule_da)
        self.t = 0
    
    def decide(self, state: Dict) -> float:
        """APRÈS-MIDI: MPC réoptimise avec pénalités"""
        if self.schedule_da is None:
            return 0
        
        soc = state.get('soc', 0.5)
        prices_da_remaining = np.array(state.get('prices_DA_remaining', []))
        prices_id_remaining = np.array(state.get('prices_ID_remaining', []))
        
        # Réoptimiser avec horizon 24h
        optimal_power = self.intraday_mpc.optimize_intraday(
            horizon=24,
            prices_da_remaining=prices_da_remaining,
            prices_id_remaining=prices_id_remaining,
            soc_current=soc
        )
        
        self.t += 1
        return float(optimal_power)
class SimpleBatterySimulator:
    """
    Simulateur de batterie simplifié.
    Utilisé si common.simulators.BatterySimulator n'est pas disponible.
    """
    
    def __init__(self, 
                 battery_capacity: float = 100,
                 battery_power: float = 50,
                 efficiency_charge: float = 0.95,
                 efficiency_discharge: float = 0.95,
                 **kwargs):  # Ignore les paramètres supplémentaires
        
        self.capacity = battery_capacity
        self.max_power = battery_power
        self.eta_c = efficiency_charge
        self.eta_d = efficiency_discharge
        
        self.soc = 0.5
        self.energy_in = 0
        self.energy_out = 0
        self.health = 1.0
    
    def reset(self, soc_init: float = 0.5):
        """Reset la batterie."""
        self.soc = soc_init
        self.energy_in = 0
        self.energy_out = 0
        self.health = 1.0
    
    def step(self, power_requested: float) -> tuple:
        """
        Exécute un pas de temps (15 min).
        
        Args:
            power_requested: Puissance demandée (>0 = décharge, <0 = charge)
        
        Returns:
            (power_actual, info)
        """
        
        dt = 0.25  # 15 min en heures
        
        # Limiter la puissance
        power = np.clip(power_requested, -self.max_power, self.max_power)
        
        if power < 0:  # Charge
            # Énergie disponible pour charger
            max_energy = (1 - self.soc) * self.capacity
            energy = min(-power * dt * self.eta_c, max_energy)
            power_actual = -energy / dt / self.eta_c
            self.soc += energy / self.capacity
            self.energy_in += abs(energy)
        else:  # Décharge
            # Énergie disponible pour décharger
            max_energy = self.soc * self.capacity
            energy = min(power * dt / self.eta_d, max_energy)
            power_actual = energy / dt * self.eta_d
            self.soc -= energy / self.capacity
            self.energy_out += abs(energy)
        
        # SOC bounds
        self.soc = np.clip(self.soc, 0, 1)
        
        # Dégradation simplifiée
        cycle_fraction = abs(power_actual) * dt / (2 * self.capacity)
        self.health -= cycle_fraction * 0.00001
        
        return power_actual, {'soc': self.soc}
    
    def get_soc_true(self) -> float:
        """Retourne le SOC."""
        return self.soc
    
    def get_state(self) -> dict:
        """Retourne l'état complet."""
        cycle_count = (self.energy_in + self.energy_out) / (2 * self.capacity)
        return {
            'soc': self.soc,
            'health': self.health,
            'cycle_count': cycle_count,
            'energy_in': self.energy_in,
            'energy_out': self.energy_out
        }


# Utiliser SimpleBatterySimulator si BatterySimulator n'est pas disponible
if BatterySimulator is None:
    BatterySimulator = SimpleBatterySimulator
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10
COLORS = {
    'Day-Ahead': '#E74C3C',
    'MPC_Basic': '#3498DB',
    'MPC_Adaptive': '#9B59B6',
    'MPC_Hybrid': '#1ABC9C',
    'MPC_Robust': '#F39C12',
    'MPC_Ultimate': '#27AE60',
    'price_DA': '#2C3E50',
    'price_ID': '#E67E22',
}


# ═══════════════════════════════════════════════════════════════════════════════
#                        CONTRÔLEURS DE BASE
# ═══════════════════════════════════════════════════════════════════════════════





# ════════════════════════════════════════════════════════════════════════════════
#                        CONTRÔLEURS CORRIGÉS
# ════════════════════════════════════════════════════════════════════════════════


# ════════════════════════════════════════════════════════════════════════════════

class DayAheadController:
    """Advanced Day-Ahead with 900 kWh battery"""
    
    def __init__(self, capacity_kwh=900, max_power_kw=200):
        self.optimizer = AdvancedDayAheadOptimizer(
            capacity_kwh=capacity_kwh,
            max_power_kw=max_power_kw
        )
        self.schedule = None
        self.t = 0
        self.name = "Day-Ahead-Advanced"
    
    def plan(self, prices_DA: np.ndarray, soc_init: float = 0.5):
        try:
            result = self.optimizer.optimize(
                price_forecast=prices_DA,
                soc_init=soc_init,
                soc_final=soc_init,
                aggressive=True
            )
            
            power_data = result.get('power', None)
            if power_data is None:
                self.schedule = np.zeros(len(prices_DA))
            elif isinstance(power_data, str):
                numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', power_data)
                self.schedule = np.array([float(x) for x in numbers], dtype=float)
            else:
                self.schedule = np.array(power_data, dtype=float)
            
            if len(self.schedule) != len(prices_DA):
                self.schedule = np.zeros(len(prices_DA))
        except:
            self.schedule = np.zeros(len(prices_DA))
        
        self.t = 0
    
    def decide(self, state: Dict) -> float:
        if self.schedule is None or self.t >= len(self.schedule):
            return 0
        action = float(self.schedule[self.t])
        self.t += 1
        return action


class RollingHorizonMPCController:
    """Advanced Rolling Horizon with 900 kWh battery"""
    
    def __init__(self, capacity_kwh=900, max_power_kw=200):
        self.optimizer = AdvancedDayAheadOptimizer(
            capacity_kwh=capacity_kwh,
            max_power_kw=max_power_kw
        )
        self.schedule = None
        self.t = 0
        self.name = "MPC_RollingHorizon-Advanced"
    
    def plan(self, prices_DA: np.ndarray, soc_init: float = 0.5):
        try:
            result = self.optimizer.optimize(
                price_forecast=prices_DA,
                soc_init=soc_init,
                soc_final=soc_init,
                aggressive=True
            )
            
            power_data = result.get('power', None)
            if power_data is None:
                self.schedule = np.zeros(len(prices_DA))
            elif isinstance(power_data, str):
                numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', power_data)
                self.schedule = np.array([float(x) for x in numbers], dtype=float)
            else:
                self.schedule = np.array(power_data, dtype=float)
            
            if len(self.schedule) != len(prices_DA):
                self.schedule = np.zeros(len(prices_DA))
        except:
            self.schedule = np.zeros(len(prices_DA))
        
        self.t = 0
    
    def decide(self, state: Dict) -> float:
        if self.schedule is None or self.t >= len(self.schedule):
            return 0
        action = float(self.schedule[self.t])
        self.t += 1
        return action





class BasicMPCController:
    """MPC basique avec 900 kWh"""
    
    def __init__(self, horizon: int = 24, capacity_kwh=900, max_power_kw=200):
        self.horizon = horizon
        self.optimizer = AdvancedDayAheadOptimizer(
            capacity_kwh=capacity_kwh,
            max_power_kw=max_power_kw
        )
        self.name = "MPC_Basic"
    
    def plan(self, prices_DA: np.ndarray, soc_init: float = 0.5):
        pass
    
    def decide(self, state: Dict) -> float:
        if state is None:
            return 0
        
        soc = state.get('soc', 0.5)
        prices = state.get('prices_DA_remaining', [])
        
        horizon = min(self.horizon, len(prices))
        if horizon < 2:
            return 0
        
        try:
            result = self.optimizer.optimize(
                price_forecast=prices[:horizon],
                soc_init=soc,
                soc_final=soc,
                aggressive=False
            )
            
            power_data = result.get('power', None)
            if power_data is None:
                return 0
            elif isinstance(power_data, str):
                numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', power_data)
                powers = np.array([float(x) for x in numbers], dtype=float)
            else:
                powers = np.array(power_data, dtype=float)
            
            if len(powers) > 0:
                return float(powers[0])
            else:
                return 0
        except:
            return 0


class RollingHorizonMPCController:
    """MPC Rolling Horizon - re-optimize chaque jour"""
    
    def __init__(self, horizon=24):
        self.optimizer = DayAheadOptimizer()
        self.horizon = horizon
        self.name = "MPC_RollingHorizon"
        self.schedule = None
        self.t = 0
    
    def plan(self, prices_DA: np.ndarray, soc_init: float = 0.5):
        try:
            result = self.optimizer.optimize(
                price_forecast=prices_DA,
                pv_forecast=np.zeros(len(prices_DA)),
                demand_forecast=np.zeros(len(prices_DA)),
                soc_init=soc_init,
                soc_final=soc_init
            )
            
            power_data = result.get('power', None)
            if power_data is None:
                self.schedule = np.zeros(len(prices_DA))
            elif isinstance(power_data, str):
                numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', power_data)
                self.schedule = np.array([float(x) for x in numbers], dtype=float)
            else:
                self.schedule = np.array(power_data, dtype=float)
            
            if len(self.schedule) != len(prices_DA):
                self.schedule = np.zeros(len(prices_DA))
        except:
            self.schedule = np.zeros(len(prices_DA))
        
        self.t = 0
    
    def decide(self, state: Dict) -> float:
        if self.schedule is None or self.t >= len(self.schedule):
            return 0
        action = float(self.schedule[self.t])
        self.t += 1
        return action


# ════════════════════════════════════════════════════════════════════════════════
#                        BATTERIE SIMPLE
# ════════════════════════════════════════════════════════════════════════════════

class SimpleBatterySimulator:
    """Batterie simple - basée sur test_5"""
    
    def __init__(self, battery_capacity=100, battery_power=50):
        self.capacity = battery_capacity / 1000  # MWh
        self.max_power = battery_power / 1000  # MW
        self.soc = 0.5
        self.dt = 0.25
    
    def reset(self, soc_init=0.5):
        self.soc = soc_init
    
    def step(self, power_mw):
        power = np.clip(power_mw, -self.max_power, self.max_power)
        
        if power >= 0:  # Discharge
            de = power * self.dt / 0.94
        else:  # Charge
            de = power * self.dt * 0.94
        
        self.soc += de / self.capacity
        self.soc = np.clip(self.soc, 0.1, 0.95)
        
        return power, self.soc
    
    def get_soc(self):
        return self.soc


# ════════════════════════════════════════════════════════════════════════════════
#                        BACKTESTER SIMPLIFIÉ
# ════════════════════════════════════════════════════════════════════════════════


class DayAheadControllerWithForecast:
    def __init__(self, forecaster_service, capacity_kwh=900, max_power_kw=200):
        self.forecaster_service = forecaster_service
        self.optimizer = AdvancedDayAheadOptimizer(capacity_kwh, max_power_kw)
        self.schedule = None
        self.t = 0
        self.name = "DA_with_AIForecast"
    
    def plan(self, prices_DA_historical: np.ndarray, soc_init: float = 0.5):
        """Plan using AI forecast"""
        
        df_hist = pd.DataFrame({
            'timestamp': pd.date_range(end=datetime.now(), periods=len(prices_DA_historical), freq='15min'),
            'price': prices_DA_historical
        })
        
        prices_forecast = self.forecaster_service.get_forecast_da_24h(df_hist)
        
        print(f"  🤖 AI Forecast: {prices_forecast.min():.2f}-{prices_forecast.max():.2f} EUR/MWh")
        
        result = self.optimizer.optimize(
            price_forecast=prices_forecast,
            soc_init=soc_init,
            soc_final=None,
            aggressive=True
        )
        
        power_data = result.get('power', None)
        if power_data is None:
            self.schedule = np.zeros(96)
        elif isinstance(power_data, str):
            numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', power_data)
            self.schedule = np.array([float(x) for x in numbers], dtype=float)
        else:
            self.schedule = np.array(power_data, dtype=float)
        
        if len(self.schedule) != 96:
            self.schedule = np.zeros(96)
        
        self.t = 0
    
    def decide(self, state: Dict) -> float:
        if self.schedule is None or self.t >= len(self.schedule):
            return 0
        action = float(self.schedule[self.t])
        self.t += 1
        return action


class RollingHorizonMPCControllerWithForecast:
    """Rolling Horizon MPC avec AI Price Forecast"""
    
    def __init__(self, forecaster_service, capacity_kwh=900, max_power_kw=200):
        self.forecaster_service = forecaster_service
        self.optimizer = AdvancedDayAheadOptimizer(capacity_kwh, max_power_kw)
        self.schedule = None
        self.t = 0
        self.name = "MPC_RollingHorizon_AIForecast"
    
    def plan(self, prices_DA_historical: np.ndarray, soc_init: float = 0.5):
        """Plan using AI forecast"""
        
        df_hist = pd.DataFrame({
            'timestamp': pd.date_range(end=datetime.now(), periods=len(prices_DA_historical), freq='15min'),
            'price': prices_DA_historical
        })
        
        prices_forecast = self.forecaster_service.get_forecast_da_24h(df_hist)
        
        print(f"  🤖 AI Forecast: {prices_forecast.min():.2f}-{prices_forecast.max():.2f} EUR/MWh")
        
        result = self.optimizer.optimize(
            price_forecast=prices_forecast,
            soc_init=soc_init,
            soc_final=None,
            aggressive=True
        )
        
        power_data = result.get('power', None)
        if power_data is None:
            self.schedule = np.zeros(96)
        elif isinstance(power_data, str):
            numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', power_data)
            self.schedule = np.array([float(x) for x in numbers], dtype=float)
        else:
            self.schedule = np.array(power_data, dtype=float)
        
        if len(self.schedule) != 96:
            self.schedule = np.zeros(96)
        
        self.t = 0
    
    def decide(self, state: Dict) -> float:
        if self.schedule is None or self.t >= len(self.schedule):
            return 0
        action = float(self.schedule[self.t])
        self.t += 1
        return action
    
    def decide(self, state: Dict) -> float:
        if self.schedule is None or self.t >= len(self.schedule):
            return 0
        action = float(self.schedule[self.t])
        self.t += 1
        return action

class SimpleBacktester:
    """Backtester avec vraies données"""
    
    def __init__(self, battery_capacity=100, battery_power=50):
        self.battery_capacity = battery_capacity
        self.battery_power = battery_power
        self.strategies = {}
        self.results = {}
        self.prices_DA = None
        self.prices_ID = None
        self.n_days = 0
    
    def add_strategy(self, name, controller):
        controller.name = name
        self.strategies[name] = controller
    
    # ✅ AJOUTER CETTE MÉTHODE
    def load_real_data(self, zone='DE_LU', n_days=7):
        """Charger VRAIES données DA + ID (SMARD)"""
        print(f"\n[DATA] Loading REAL data from ENTSO-E...")
        
        try:
            loader = PriceDataLoader()
            result = loader.load_all_prices(zone=zone, n_days=n_days)
            
            df_da = result['day_ahead']
            df_id = result.get('intraday', pd.DataFrame())  # ← Charger ID!
            
            if len(df_da) == 0:
                print("  ❌ No data loaded - using synthetic")
                self.load_synthetic_data(n_days)
                return False
            
            # Grouper par date
            df_da['date'] = df_da['timestamp'].dt.date
            dates = sorted(df_da['date'].unique())[:n_days]
            
            print(f"  Found {len(dates)} days of data")
            
            prices_da_all = []
            prices_id_all = []
            
            for date in dates:
                day_data_da = df_da[df_da['date'] == date]['price'].values
                
                print(f"    Day {date}: {len(day_data_da)} DA prices", end='')
                
                if len(day_data_da) == 0:
                    print(f" - SKIP")
                    continue
                
                # ✅ Interpoler DA à 96 points
                x_old = np.linspace(0, 1, len(day_data_da))
                x_new = np.linspace(0, 1, 96)
                day_prices_da = np.interp(x_new, x_old, day_data_da)
                prices_da_all.extend(day_prices_da)
                
                # ✅ VRAIES données Intraday (SMARD)
                if len(df_id) > 0:
                    df_id['date'] = df_id['timestamp'].dt.date
                    day_data_id = df_id[df_id['date'] == date]['price'].values
                    
                    if len(day_data_id) > 0:
                        # Interpoler ID aux 96 points de la journée
                        x_old_id = np.linspace(0, 1, len(day_data_id))
                        x_new_id = np.linspace(0, 1, 96)
                        day_prices_id = np.interp(x_new_id, x_old_id, day_data_id)
                        prices_id_all.extend(day_prices_id)
                        print(f", {len(day_data_id)} REAL ID prices")
                    else:
                        # Fallback: ID = DA + variation (backup)
                        day_prices_id = day_prices_da + 2 * np.random.randn(96)
                        prices_id_all.extend(day_prices_id)
                        print(f" - ID fallback")
                else:
                    # Pas de données ID: utiliser DA + variation
                    day_prices_id = day_prices_da + 2 * np.random.randn(96)
                    prices_id_all.extend(day_prices_id)
                    print(f" - ID simulated")
            
            if len(prices_da_all) == 0:
                print("  ❌ No prices extracted - using synthetic")
                self.load_synthetic_data(n_days)
                return False
            
            self.prices_DA = np.array(prices_da_all, dtype=float)
            self.prices_DA_forecast = self.prices_DA.copy()
            self.prices_ID = np.array(prices_id_all, dtype=float)
            self.n_days = len(self.prices_DA) // 96
            
            # ✅ Calculer spread réel
            spread = self.prices_ID - self.prices_DA
            
            print(f"\n  ✅ Loaded {len(self.prices_DA)} timesteps ({self.n_days} days)")
            print(f"     DA: {self.prices_DA.min():.2f} - {self.prices_DA.max():.2f} EUR/MWh")
            print(f"     ID: {self.prices_ID.min():.2f} - {self.prices_ID.max():.2f} EUR/MWh")
            print(f"     Spread (ID-DA): {spread.mean():.2f} avg, {spread.min():.2f} min, {spread.max():.2f} max")
            
            return True
        
        except Exception as e:
            print(f"  ❌ Error: {e}")
            print(f"     Falling back to synthetic data...")
            self.load_synthetic_data(n_days)
            return False
    def load_synthetic_data(self, n_days=7):
        """Générer données synthétiques (fallback)"""
        print(f"\n[DATA] Generating synthetic {n_days} days...")
        
        self.prices_DA = []
        self.prices_ID = []
        
        for day in range(n_days):
            base = 100 + 50 * np.sin(2*np.pi * day / n_days)
            prices_da = base + 30 * np.sin(2*np.pi * np.arange(96) / 96)
            prices_id = prices_da + 5 * np.random.randn(96)
            
            self.prices_DA.extend(prices_da)
            self.prices_ID.extend(prices_id)
        
        self.prices_DA = np.array(self.prices_DA)
        self.prices_ID = np.array(self.prices_ID)
        self.n_days = n_days
        
        # ✅ AJOUTER ICI AUSSI!
        self.prices_DA_forecast = self.prices_DA.copy()
        
        print(f"  ✅ Generated {n_days*96} timesteps")
    
    def run_strategy(self, name, controller):
        """Exécuter stratégie"""
        print(f"\n[BACKTEST] {name}...")
        
        total_revenue = 0
        soc_real = 0.5  # ← Initial SoC
        
        for day in range(self.n_days):
            start_idx = day * 96
            prices_da_forecast = self.prices_DA_forecast[start_idx:start_idx+96]
            prices_da_day = self.prices_DA[start_idx:start_idx+96]
            prices_id_day = self.prices_ID[start_idx:start_idx+96]
            
            # ✅ Donner le SoC réel du jour (du jour précédent)
            if hasattr(controller, 'plan'):
                controller.plan(prices_da_forecast, soc_init=soc_real)
            
            battery = SimpleBatterySimulator(self.battery_capacity, self.battery_power)
            battery.reset(soc_real)
            
            for t in range(96):
                state = {
                    'soc': battery.soc,
                    'price_DA': prices_da_day[t],
                    'price_ID_mid': prices_id_day[t],
                    'prices_DA_remaining': prices_da_day[t:].tolist(),
                    'prices_ID_remaining': prices_id_day[t:].tolist()
                }
                
                action = controller.decide(state)
                power, soc = battery.step(action)
                revenue = power * prices_id_day[t] * battery.dt
                total_revenue += revenue
            
            # ✅ IMPORTANT: Prendre le SoC réel du jour
            soc_real = battery.get_soc()  # ← C'EST LA CLÉ!
            
            print(f"  Day {day}: SoC init={soc_real:.1f}%, final={battery.get_soc():.1f}%")
        
        print(f"  Revenue: EUR {total_revenue:+.2f} | Avg/day: EUR {total_revenue/self.n_days:+.2f}")
        
        return {
            'name': name,
            'total_revenue': total_revenue,
            'avg_per_day': total_revenue / self.n_days,
            'final_soc': soc_real
        }
    def run_all(self):
        """Exécuter toutes stratégies"""
        print("\n" + "="*80)
        print("EXÉCUTION STRATÉGIES")
        print("="*80)
        
        for name, controller in self.strategies.items():
            self.results[name] = self.run_strategy(name, controller)
    
    def print_report(self):
        """Afficher rapport"""
        print("\n" + "="*80)
        print("RÉSUMÉ COMPARATIF")
        print("="*80)
        
        df = pd.DataFrame([
            {
                'Strategy': r['name'],
                'Total Revenue (EUR)': round(r['total_revenue'], 2),
                'Avg/Day (EUR)': round(r['avg_per_day'], 2),
                'Final SoC': f"{r['final_soc']:.1%}"
            }
            for r in self.results.values()
        ])
        
        df = df.sort_values('Total Revenue (EUR)', ascending=False)
        print("\n" + df.to_string(index=False))
        
        best = df.iloc[0]
        print(f"\n🏆 WINNER: {best['Strategy']} ({best['Total Revenue (EUR)']}€)")
        
        return df
class RollingHorizonMPCController:
    """
    MPC intelligent avec:
    - Rolling Horizon (re-optimize chaque jour)
    - Arbitrage Intraday SANS pénalité
    """
    
    def __init__(self, horizon=24):
        self.optimizer = DayAheadOptimizer()
        self.horizon = horizon
        self.name = "MPC_RollingHorizon"
        self.schedule_current = None
    
    def plan(self, prices_DA: np.ndarray, soc_init: float = 0.5):
        """
        Chaque jour: RE-OPTIMIZE avec SoC réel
        """
        try:
            result = self.optimizer.optimize(
                price_forecast=prices_DA,
                pv_forecast=np.zeros(len(prices_DA)),
                demand_forecast=np.zeros(len(prices_DA)),
                soc_init=soc_init,  # ← SoC RÉEL (pas prédiction!)
                soc_final=soc_init
            )
            
            if 'power' in result:
                schedule = result['power']
                print(f"Schedule: min={min(schedule)}, max={max(schedule)}")
                power_data = result['power']
                if isinstance(power_data, str):
                    import re
                    numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', power_data)
                    self.schedule_current = np.array([float(x) for x in numbers])
                else:
                    self.schedule_current = np.array(power_data)
            else:
                self.schedule_current = np.zeros(len(prices_DA))
            
            self.t = 0
        except:
            self.schedule_current = np.zeros(len(prices_DA))
            self.t = 0
    
    def decide(self, state: Dict) -> float:
        """
        À chaque timestep:
        1. Respecter schedule DA (contracté)
        2. Arbitrage Intraday si profitable
        """
        if self.schedule_current is None or self.t >= len(self.schedule_current):
            return 0
        
        # Schedule contracté
        p_committed = self.schedule_current[self.t]
        
        # Arbitrage Intraday OPTIONNEL
        price_da = state.get('price_DA', 50)
        price_id = state.get('price_ID', {}).get('mid', price_da)
        
        spread = price_id - price_da
        
        # Arbitrage petit (2-5%)
        if spread > 3:  # Profitable
            p_arb = min(2.5, abs(p_committed) * 0.1)  # 2.5 kW max ou 10% action
            p_total = p_committed + np.sign(spread) * p_arb
        else:
            p_total = p_committed
        
        self.t += 1
        return float(p_total)
# ═══════════════════════════════════════════════════════════════════════════════
#                        VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def plot_all_advanced(bt: SimpleBacktester, output_dir: str = 'results'):
    """Génère tous les graphiques avancés."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*80)
    print("GÉNÉRATION DES GRAPHIQUES AVANCÉS")
    print("="*80)
    
    time_hours = np.arange(bt.n_steps) / 4
    
    # ─────────────────────────────────────────────────────────
    # 1. PRIX DA vs ID
    # ─────────────────────────────────────────────────────────
    
    fig1, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    
    ax = axes[0]
    ax.plot(time_hours, bt.prices_DA, color=COLORS['price_DA'], 
            label='Day-Ahead', linewidth=1.5)
    
    id_label = 'Intraday (RÉEL)' if bt.is_id_real else 'Intraday (Simulé)'
    ax.plot(time_hours, bt.prices_ID['mid'], color=COLORS['price_ID'],
            label=id_label, linewidth=1, alpha=0.8)
    ax.fill_between(time_hours, bt.prices_ID['ask'], bt.prices_ID['bid'],
                    color=COLORS['price_ID'], alpha=0.2)
    
    ax.set_ylabel('Prix (€/MWh)')
    ax.set_title(f'Prix Électricité - {bt.source_da} + {bt.source_id}', fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    for d in range(bt.n_days):
        ax.axvline(x=d * 24, color='gray', linestyle='--', alpha=0.3)
    
    ax = axes[1]
    spread = (bt.prices_ID['mid'] - bt.prices_DA) / bt.prices_DA * 100
    colors = ['green' if s < 0 else 'red' for s in spread]
    ax.bar(time_hours, spread, color=colors, alpha=0.6, width=0.2)
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.axhline(y=5, color='red', linestyle='--', alpha=0.5, label='Seuil arbitrage')
    ax.axhline(y=-5, color='green', linestyle='--', alpha=0.5)
    ax.set_xlabel('Temps (heures)')
    ax.set_ylabel('Spread ID/DA (%)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig1.savefig(f'{output_dir}/01_prices_comparison.png', dpi=150, bbox_inches='tight')
    print(f"[SAVED] {output_dir}/01_prices_comparison.png")
    
    # ─────────────────────────────────────────────────────────
    # 2. REVENUE CUMULÉ
    # ─────────────────────────────────────────────────────────
    
    fig2, ax = plt.subplots(figsize=(16, 6))
    
    for name, r in bt.results.items():
        h = r['history']
        color = COLORS.get(name, 'gray')
        lw = 2.5 if 'MPC' in name else 1.5
        ax.plot(h['time'] / 4, h['cumulative_revenue'], 
                label=f"{name} ({r['total_revenue']:+.2f}€)",
                color=color, linewidth=lw)
    
    for d in range(bt.n_days):
        ax.axvline(x=d * 24, color='gray', linestyle='--', alpha=0.3)
    
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_xlabel('Temps (heures)')
    ax.set_ylabel('Revenue Cumulé (€)')
    ax.set_title('Revenue Cumulé - Comparaison Stratégies', fontweight='bold')
    ax.legend(loc='upper left', ncol=2)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig2.savefig(f'{output_dir}/02_cumulative_revenue.png', dpi=150, bbox_inches='tight')
    print(f"[SAVED] {output_dir}/02_cumulative_revenue.png")
    
    # ─────────────────────────────────────────────────────────
    # 3. TRAJECTOIRES SOC
    # ─────────────────────────────────────────────────────────
    
    fig3, ax = plt.subplots(figsize=(16, 6))
    
    for name, r in bt.results.items():
        h = r['history']
        ax.plot(h['time'] / 4, h['soc'] * 100, 
                label=name, color=COLORS.get(name, 'gray'),
                linewidth=2 if 'MPC' in name else 1.5)
    
    # Safe bands
    ax.axhline(y=10, color='red', linestyle='--', alpha=0.5, label='Safe band')
    ax.axhline(y=90, color='red', linestyle='--', alpha=0.5)
    ax.fill_between(time_hours, 0, 10, color='red', alpha=0.1)
    ax.fill_between(time_hours, 90, 100, color='red', alpha=0.1)
    
    ax.set_xlabel('Temps (heures)')
    ax.set_ylabel('État de Charge (%)')
    ax.set_title('Trajectoires SOC', fontweight='bold')
    ax.legend(loc='upper right', ncol=2)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig3.savefig(f'{output_dir}/03_soc_trajectories.png', dpi=150, bbox_inches='tight')
    print(f"[SAVED] {output_dir}/03_soc_trajectories.png")
    
    # ─────────────────────────────────────────────────────────
    # 4. MÉTRIQUES DE PERFORMANCE (BARRES)
    # ─────────────────────────────────────────────────────────
    
    metrics_df = bt.get_metrics_df()
    
    fig4, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    names = metrics_df['Strategy'].tolist()
    colors_list = [COLORS.get(n, 'gray') for n in names]
    x = np.arange(len(names))
    
    # Revenue
    ax = axes[0, 0]
    revenues = metrics_df['Revenue (€)'].values
    bars = ax.bar(x, revenues, color=colors_list, edgecolor='black')
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_ylabel('Revenue Total (€)')
    ax.set_title('Revenue Total', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right')
    for i, v in enumerate(revenues):
        ax.annotate(f'{v:+.1f}€', (i, v), ha='center', va='bottom' if v >= 0 else 'top')
    
    # €/cycle
    ax = axes[0, 1]
    rev_cycle = metrics_df['€/cycle'].values
    ax.bar(x, rev_cycle, color=colors_list, edgecolor='black', alpha=0.7)
    ax.set_ylabel('€ par Cycle')
    ax.set_title('Efficacité: Revenue par Cycle', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right')
    
    # Sharpe Ratio
    ax = axes[1, 0]
    sharpe = metrics_df['Sharpe'].values
    colors_sharpe = ['green' if s > 0 else 'red' for s in sharpe]
    ax.bar(x, sharpe, color=colors_sharpe, edgecolor='black', alpha=0.7)
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_ylabel('Sharpe Ratio')
    ax.set_title('Risque-Rendement: Sharpe Ratio', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right')
    
    # Max Drawdown
    ax = axes[1, 1]
    dd = metrics_df['Max Drawdown (€)'].values
    ax.bar(x, dd, color='indianred', edgecolor='black', alpha=0.7)
    ax.set_ylabel('Max Drawdown (€)')
    ax.set_title('Risque: Maximum Drawdown', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right')
    
    plt.tight_layout()
    fig4.savefig(f'{output_dir}/04_performance_metrics.png', dpi=150, bbox_inches='tight')
    print(f"[SAVED] {output_dir}/04_performance_metrics.png")
    
    # ─────────────────────────────────────────────────────────
    # 5. HEATMAP DES ACTIONS
    # ─────────────────────────────────────────────────────────
    
    fig5, axes = plt.subplots(len(bt.results), 1, figsize=(16, 2.5 * len(bt.results)), 
                               sharex=True)
    
    if len(bt.results) == 1:
        axes = [axes]
    
    for ax, (name, r) in zip(axes, bt.results.items()):
        h = r['history']
        power = h['power_actual'].reshape(bt.n_days, 96)
        
        im = ax.imshow(power, aspect='auto', cmap='RdYlGn_r', 
                       vmin=-bt.battery_power, vmax=bt.battery_power)
        ax.set_ylabel(name)
        ax.set_yticks(range(bt.n_days))
        ax.set_yticklabels([str(d) for d in bt.dates])
    
    axes[-1].set_xlabel('Heure (0-24h en pas de 15min)')
    
    plt.colorbar(im, ax=axes, label='Puissance (kW)', shrink=0.8)
    fig5.suptitle('Actions par Stratégie (Rouge=Charge, Vert=Décharge)', fontweight='bold')
    
    plt.tight_layout()
    fig5.savefig(f'{output_dir}/05_actions_heatmap.png', dpi=150, bbox_inches='tight')
    print(f"[SAVED] {output_dir}/05_actions_heatmap.png")
    
    # ─────────────────────────────────────────────────────────
    # 6. RADAR CHART
    # ─────────────────────────────────────────────────────────
    
    fig6 = plt.figure(figsize=(10, 8))
    ax = fig6.add_subplot(111, polar=True)
    
    # Métriques pour le radar
    radar_metrics = ['Revenue (€)', '€/cycle', 'Sharpe', 'Win Rate (%)', 'Health']
    n_metrics = len(radar_metrics)
    
    # Normaliser les données
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]
    
    for name in names:
        row = metrics_df[metrics_df['Strategy'] == name].iloc[0]
        values = []
        
        for metric in radar_metrics:
            val = row[metric]
            col_min = metrics_df[metric].min()
            col_max = metrics_df[metric].max()
            
            if col_max - col_min > 0:
                norm = (val - col_min) / (col_max - col_min)
            else:
                norm = 0.5
            values.append(norm)
        
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=name, 
                color=COLORS.get(name, 'gray'))
        ax.fill(angles, values, alpha=0.1, color=COLORS.get(name, 'gray'))
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_metrics)
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.set_title('Comparaison Multi-Critères (Normalisé)', fontweight='bold', pad=20)
    
    plt.tight_layout()
    fig6.savefig(f'{output_dir}/06_radar_comparison.png', dpi=150, bbox_inches='tight')
    print(f"[SAVED] {output_dir}/06_radar_comparison.png")
    
    # ─────────────────────────────────────────────────────────
    # 7. DRAWDOWN ANALYSIS
    # ─────────────────────────────────────────────────────────
    
    fig7, ax = plt.subplots(figsize=(16, 6))
    
    for name, r in bt.results.items():
        h = r['history']
        cumulative = h['cumulative_revenue']
        peak = np.maximum.accumulate(cumulative)
        drawdown = peak - cumulative
        
        ax.fill_between(h['time'] / 4, 0, -drawdown, alpha=0.3,
                       color=COLORS.get(name, 'gray'), label=name)
    
    ax.set_xlabel('Temps (heures)')
    ax.set_ylabel('Drawdown (€)')
    ax.set_title('Analyse des Drawdowns', fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig7.savefig(f'{output_dir}/07_drawdown_analysis.png', dpi=150, bbox_inches='tight')
    print(f"[SAVED] {output_dir}/07_drawdown_analysis.png")
    
    print(f"\n[OK] Tous les graphiques sauvegardés dans '{output_dir}/'")
    
    return [fig1, fig2, fig3, fig4, fig5, fig6, fig7]


# ═══════════════════════════════════════════════════════════════════════════════
#                        MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """Fonction principale"""
    
    print("\n" + "="*80)
    print("BACKTESTING - 900 kWh BATTERY - VRAIES DONNÉES ENTSO-E")
    print("="*80)
    
    forecaster_service = load_price_forecaster()
    
    bt = SimpleBacktester(battery_capacity=900, battery_power=200)
    
    # ✅ Charger VRAIES données avec vérification
    print("\n[STEP 1] Attempting to load REAL data from ENTSO-E...")
    success = bt.load_real_data(zone='DE_LU', n_days=7)
    
    # ✅ Vérifier le résultat
    if not success:
        print("\n❌ FAILED: Fell back to SYNTHETIC data")
        print("   This means:")
        print("   - No internet connection?")
        print("   - API blocked by firewall?")
        print("   - API down?")
        return None
    else:
        print("\n✅ SUCCESS: Using REAL ENTSO-E data!")
        print(f"   Spread: {(bt.prices_ID - bt.prices_DA).mean():.2f} EUR/MWh")
    
    # ✅ Ajouter stratégies
    print("\n[STEP 2] Running strategies...")
    
    forecaster_service = load_price_forecaster()
    
    bt.add_strategy('DA_with_AIForecast', 
                   DayAheadControllerWithForecast(
                       forecaster_service,
                       capacity_kwh=900, 
                       max_power_kw=200
                   ))
    
    bt.add_strategy('MPC_RollingHorizon_AIForecast', 
                   RollingHorizonMPCControllerWithForecast(
                       forecaster_service,
                       capacity_kwh=900, 
                       max_power_kw=200
                   ))
    
    # Exécuter
    bt.run_all()
    df = bt.print_report()
    
    # Sauvegarder
    os.makedirs('results', exist_ok=True)
    df.to_csv('results/backtest_with_real_data.csv', index=False)
    print(f"\n✅ Results saved: results/backtest_with_real_data.csv")
    
    return bt


if __name__ == '__main__':
    bt = main()