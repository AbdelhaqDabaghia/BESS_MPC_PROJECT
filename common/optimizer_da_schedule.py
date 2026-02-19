import numpy as np
import cvxpy as cp
import logging
from .config import BATTERY
from .utils import setup_logging

logger = setup_logging(__name__)


class DAScheduleOptimizer:
    """
    Day-Ahead Optimizer - Crée le SCHEDULE du jour
    
    Ce schedule est un CONTRAT immutable au marché
    On doit le respecter ou payer des pénalités
    """
    
    def __init__(self, capacity_kwh=900, max_power_kw=200):
        self.capacity = capacity_kwh
        self.max_power = max_power_kw
        self.dt = 15 / 60
        self.efficiency = 0.94
        
        logger.info(f"[OK] DA Schedule optimizer initialized: "
                   f"capacity={self.capacity}kWh, max_power={self.max_power}kW")
    
    def optimize(self, price_forecast_da, soc_init=0.5, soc_final=0.5):
        """
        Créer le schedule optimal pour le jour
        
        Args:
            price_forecast_da: Prix DA prévus (96 points)
            soc_init: SoC initial (fraction)
            soc_final: SoC final souhaité
        
        Returns:
            schedule_da: Power array (kW) - C'EST LE CONTRAT!
        """
        
        N = len(price_forecast_da)
        price = np.array(price_forecast_da, dtype=float)
        
        # Variables
        P = cp.Variable(N)  # Power schedule (kW)
        SoC = cp.Variable(N + 1)  # SoC trajectory
        
        # Objectif: Maximiser revenue
        revenue = cp.sum(cp.multiply(P, price)) * self.dt / 1000
        
        # Contraintes
        constraints = []
        
        # SoC initial
        constraints.append(SoC[0] == soc_init * self.capacity)
        
        # Energy balance
        for t in range(N):
            constraints.append(SoC[t+1] == SoC[t] - P[t] * self.dt / self.efficiency)
        
        # SoC bounds (prudent pour schedule du matin)
        min_soc = 0.20 * self.capacity  # Garder minimum 20%
        max_soc = 0.80 * self.capacity  # Pas au maximum
        constraints.append(SoC >= min_soc)
        constraints.append(SoC <= max_soc)
        
        # Power bounds
        constraints.append(P >= -self.max_power)
        constraints.append(P <= self.max_power)
        
        # Power ramp (smooth schedule)
        max_ramp = self.max_power * 0.25
        for t in range(N - 1):
            constraints.append(cp.abs(P[t+1] - P[t]) <= max_ramp)
        
        # Final SoC
        constraints.append(SoC[N] >= soc_final * self.capacity - 5)  # Flexible
        
        # Solve
        problem = cp.Problem(cp.Maximize(revenue), constraints)
        
        try:
            problem.solve(solver=cp.SCS, verbose=False)
            
            # ✅ Vérifier que le solve a réussi
            if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                logger.warning(f"Solver status: {problem.status} - Using fallback schedule")
                return {
                    'schedule': np.zeros(N),
                    'revenue_forecast': 0,
                    'soc_init': soc_init,
                    'soc_final': soc_final,
                }
            
            schedule = P.value if P.value is not None else np.zeros(N)
            soc_final_actual = float(SoC.value[-1]) / self.capacity if SoC.value is not None else soc_final
            
            logger.info(f"[OK] DA Schedule created")
            logger.info(f"   Revenue forecast: €{float(revenue.value):.2f}")
            logger.info(f"   Power range: {schedule.min():.1f} - {schedule.max():.1f} kW")
            
            return {
                'schedule': schedule,
                'revenue_forecast': float(revenue.value) if revenue.value is not None else 0,
                'soc_init': soc_init,
                'soc_final': soc_final_actual,
            }

        except Exception as e:
            logger.error(f"[ERROR] DA Schedule failed: {e}")
            return {
                'schedule': np.zeros(N),
                'revenue_forecast': 0,
                'soc_init': soc_init,
                'soc_final': soc_final,
            }