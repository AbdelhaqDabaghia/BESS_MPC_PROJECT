# FILE: common/mpc_solver.py
"""
MPC Real-time Controller
"""

import numpy as np
from .optimizer_dayahead import DayAheadOptimizer
import logging
import re

logger = logging.getLogger(__name__)


class MPCController:
    """Contrôleur MPC temps réel"""
    
    def __init__(self, horizon=16, dt_min=15, capacity=100, max_power=50):
        """
        Args:
            horizon: Nombre de steps ahead
            dt_min: Résolution (min)
            capacity: Capacité (kWh)
            max_power: Puissance max (kW)
        """
        self.optimizer = DayAheadOptimizer()
        self.horizon = horizon
        self.dt = dt_min / 60
        self.capacity = capacity
        self.max_power = max_power
        
        logger.info(f"MPC initialized: horizon={horizon}, capacity={capacity}kWh")
    
    def compute_setpoint(self, current_soc, price_forecast, pv_forecast, demand_forecast):
        """Calculer setpoint puissance"""
        try:
            result = self.optimizer.optimize(
                price_forecast=price_forecast,
                pv_forecast=pv_forecast,
                demand_forecast=demand_forecast,
                soc_init=current_soc,
                soc_final=current_soc
            )
            
            if 'power' in result:
                power_data = result['power']
                
                if isinstance(power_data, str):
                    numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', power_data)
                    power_array = np.array([float(x) for x in numbers])
                else:
                    power_array = np.array(power_data)
                
                P_setpoint = float(power_array[0])
                return P_setpoint, result
            else:
                return 0.0, None
        
        except Exception as e:
            logger.error(f"MPC failed: {e}")
            return 0.0, None
    
    def compute(self, state, forecast):
        """Interface générique"""
        current_soc = state.get('soc', 0.5)
        prices = forecast.get('prices', np.zeros(self.horizon))
        pv = forecast.get('pv', np.zeros(self.horizon))
        demand = forecast.get('demand', np.zeros(self.horizon))
        
        P_setpoint, _ = self.compute_setpoint(
            current_soc=current_soc,
            price_forecast=prices,
            pv_forecast=pv,
            demand_forecast=demand
        )
        return P_setpoint

if __name__ == '__main__':
    # Test rapide
    mpc = MPCController(horizon_steps=16)
    
    # Données test
    current_soc = 0.5
    prices = np.array([50 + 10*np.sin(2*np.pi*t/16) for t in range(16)])
    pv = np.array([30 * np.sin(np.pi * t / 16) for t in range(16)])
    demand = np.array([30 + 5*np.sin(2*np.pi*t/16) for t in range(16)])
    
    P_setpoint, forecast = mpc.compute_setpoint(
        current_soc=current_soc,
        price_forecast=prices,
        pv_forecast=pv,
        demand_forecast=demand
    )
    
    print(f"\nTest MPC Controller:")
    print(f"  Current SoC: {current_soc:.1%}")
    print(f"  Computed setpoint: {P_setpoint:+.3f} MW")