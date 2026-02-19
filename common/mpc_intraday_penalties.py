import numpy as np
import cvxpy as cp
import logging
from .config import BATTERY
from .utils import setup_logging

logger = setup_logging(__name__)


class IntraDayMPCController:
    """
    Intraday MPC - Réoptimise avec le schedule DA
    
    Logique:
    1. Respecte le contrat DA (avec pénalités si déviation)
    2. Arbitrage ID seulement si profitable APRÈS pénalités
    
    Pénalité = |P_actual - P_da| × Price_ID × coeff_penalty
    Coeff penalty = 2.0 (Luxembourg)
    """
    
    def __init__(self, capacity_kwh=900, max_power_kw=200, penalty_coeff=2.0):
        self.capacity = capacity_kwh
        self.max_power = max_power_kw
        self.dt = 15 / 60
        self.efficiency = 0.94
        self.penalty_coeff = penalty_coeff  # 2× pour LU
        
        logger.info(f"[OK] Intraday MPC initialized: "
                   f"capacity={self.capacity}kWh, penalty_coeff={self.penalty_coeff}×")
        
        self.schedule_da = None  # Le contrat immutable
        self.t = 0
    
    def set_da_schedule(self, schedule_da):
        """Recevoir le contrat DA du matin"""
        self.schedule_da = schedule_da
        self.t = 0
        logger.info(f"[SET] DA Schedule locked (immutable)")
    
    def optimize_intraday(self, horizon=24, prices_da_remaining=None, 
                          prices_id_remaining=None, soc_current=0.5):
        """
        Réoptimiser EN INTRADAY
        
        Contraintes:
        - Respecter P_da (avec pénalités pour déviation)
        - Seulement arbitrage ID profitable
        
        Args:
            horizon: Heures à regarder (4, 24, etc)
            prices_da_remaining: Remaining DA prices
            prices_id_remaining: Actual/forecast ID prices
            soc_current: SoC actuel (real)
        
        Returns:
            optimal_power: Power à exécuter MAINTENANT
        """
        
        if self.schedule_da is None:
            logger.warning("No DA schedule set!")
            return 0
        
        # Limiter horizon
        n_steps = min(horizon * 4, len(prices_da_remaining))  # 4 steps per hour
        
        if n_steps == 0:
            return float(self.schedule_da[self.t])
        
        # Arrays
        price_da = np.array(prices_da_remaining[:n_steps], dtype=float)
        price_id = np.array(prices_id_remaining[:n_steps], dtype=float)
        p_da_sched = np.array(self.schedule_da[self.t:self.t+n_steps], dtype=float)
        
        # Variables
        P = cp.Variable(n_steps)  # Power réel à exécuter
        SoC = cp.Variable(n_steps + 1)
        P_deviation = cp.Variable(n_steps, nonneg=True)  # |P - P_da|
        
        # Objectif: Revenue ID - Pénalités déviation DA
        revenue_id = cp.sum(cp.multiply(P, price_id)) * self.dt / 1000
        
        # Pénalité = |deviation| × price_id × coeff
        penalty = cp.sum(cp.multiply(P_deviation, price_id)) * self.penalty_coeff * self.dt / 1000
        
        objective = cp.Maximize(revenue_id - penalty)
        
        # Contraintes
        constraints = []
        
        # SoC initial
        constraints.append(SoC[0] == soc_current * self.capacity)
        
        # Energy balance
        for t in range(n_steps):
            constraints.append(SoC[t+1] == SoC[t] - P[t] * self.dt / self.efficiency)
        
        # SoC bounds
        constraints.append(SoC >= 0.05 * self.capacity)
        constraints.append(SoC <= 0.95 * self.capacity)
        
        # Power bounds
        constraints.append(P >= -self.max_power)
        constraints.append(P <= self.max_power)
        
        # Déviation = |P - P_da|
        for t in range(n_steps):
            constraints.append(P_deviation[t] >= P[t] - p_da_sched[t])
            constraints.append(P_deviation[t] >= p_da_sched[t] - P[t])
        
        # Power ramp
        for t in range(n_steps - 1):
            constraints.append(cp.abs(P[t+1] - P[t]) <= self.max_power * 0.5)
        
        # Solve
        problem = cp.Problem(objective, constraints)
        
        try:
            problem.solve(solver=cp.SCS, verbose=False, max_iters=2000)
            
            powers = P.value if P.value is not None else p_da_sched
            optimal_power = float(powers[0])
            
            # Log penalties
            deviations = P_deviation.value if P_deviation.value is not None else np.zeros(n_steps)
            total_penalty = np.sum(deviations * price_id * self.penalty_coeff * self.dt / 1000)
            
            if total_penalty > 0:
                logger.debug(f"[MPC] Deviation penalty: €{total_penalty:.2f}")
            
            return optimal_power
        
        except Exception as e:
            logger.error(f"[ERROR] Intraday optimization failed: {e}")
            return float(p_da_sched[0])


logger.info("[OK] Intraday MPC with penalties module loaded")