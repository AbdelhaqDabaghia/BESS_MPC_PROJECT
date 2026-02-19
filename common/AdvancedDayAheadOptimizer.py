import numpy as np
import cvxpy as cp
import logging
from .config import BATTERY
from .utils import setup_logging
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = setup_logging(__name__)


class AdvancedDayAheadOptimizer:
    """
    Advanced day-ahead BESS optimizer
    
    Optimizations:
    - Aggressive arbitrage (buy low, sell high)
    - Multiple cycles per day
    - Efficient use of full capacity
    - Configurable battery size
    
    Convention:
    P > 0 : Discharge (sell, earn money, SoC↓)
    P < 0 : Charge (buy, spend money, SoC↑)
    """
    
    def __init__(self, capacity_kwh=900, max_power_kw=200):
        """
        Initialize optimizer
        
        Args:
            capacity_kwh: Battery capacity (900 kWh for large systems)
            max_power_kw: Max power (kW)
        """
        self.capacity = capacity_kwh  # kWh
        self.max_power = max_power_kw  # kW
        self.dt = 15 / 60  # 15 min in hours
        self.efficiency_charge = 0.94
        self.efficiency_discharge = 0.94
        
        logger.info(f"[OK] Advanced optimizer initialized: "
                   f"capacity={self.capacity}kWh, max_power={self.max_power}kW")
    
    def optimize(self, price_forecast, pv_forecast=None, demand_forecast=None,
                 soc_init=0.5, soc_final=0.5, aggressive=True):
        """
        Solve advanced day-ahead optimization
        
        Args:
            price_forecast: Electricity prices [EUR/MWh]
            pv_forecast: PV generation [kW] (optional)
            demand_forecast: Demand [kW] (optional)
            soc_init: Initial SoC (0-1)
            soc_final: Final SoC (0-1)
            aggressive: Enable aggressive arbitrage mode
        
        Returns:
            dict with power, soc, revenue, details
        """
        
        N = len(price_forecast)
        price = np.array(price_forecast, dtype=float)
        
        # ─────────────────────────────────────────────────────────────
        # DECISION VARIABLES
        # ─────────────────────────────────────────────────────────────
        
        P = cp.Variable(N)        # Power (kW)
        SoC = cp.Variable(N + 1)  # State of Charge (kWh)
        
        # ─────────────────────────────────────────────────────────────
        # OBJECTIVE: Maximize Revenue
        # ─────────────────────────────────────────────────────────────
        
        # Base arbitrage: maximize P * price (positive P = sell high)
        arbitrage = cp.sum(cp.multiply(P, price)) * self.dt / 1000  # EUR
        
        if aggressive:
            # Bonus: Encourage cycling (more trading = more revenue)
            trading_activity = cp.sum(cp.abs(P)) * 0.001  # Small bonus per kW traded
            objective = cp.Maximize(arbitrage + trading_activity)
        else:
            objective = cp.Maximize(arbitrage)
        
        # ─────────────────────────────────────────────────────────────
        # CONSTRAINTS
        # ─────────────────────────────────────────────────────────────
        
        constraints = []
        
        # 1. Initial SoC
        constraints.append(SoC[0] == soc_init * self.capacity)
        
        # 2. Energy balance with efficiency losses
        #    ΔSoC[t] = -P[t] * dt + losses
        for t in range(N):
            if P[t].value is None or P[t].value >= 0:
                # Discharge: SoC decreases with efficiency losses
                energy_out = P[t] * self.dt  # Energy out (kWh)
                soc_change = -energy_out / self.efficiency_discharge
            else:
                # Charge: SoC increases with efficiency losses
                energy_in = -P[t] * self.dt  # Energy in (negative P)
                soc_change = energy_in * self.efficiency_charge
            
            # Simplified (pessimistic): use average efficiency
            constraints.append(
                SoC[t+1] == SoC[t] - P[t] * self.dt / np.sqrt(self.efficiency_charge * self.efficiency_discharge)
            )
        
        # 3. SoC bounds - WIDE RANGE for 900 kWh battery
        min_soc = 0.05 * self.capacity  # 5% minimum
        max_soc = 0.95 * self.capacity  # 95% maximum
        constraints.append(SoC >= min_soc)
        constraints.append(SoC <= max_soc)
        
        # 4. Final SoC - SOFT constraint (allow violation with penalty)
        soc_final_target = soc_final * self.capacity
        slack_soc = cp.Variable(nonneg=True)
        constraints.append(cp.abs(SoC[N] - soc_final_target) <= slack_soc)
        
        # Final SoC penalty (very small - we don't care much)
        final_penalty = 0.1 * slack_soc
        
        # 5. Power bounds
        constraints.append(P >= -self.max_power)  # Max charge
        constraints.append(P <= self.max_power)   # Max discharge
        
        # 6. Power ramp (smooth transitions)
        if aggressive:
            max_ramp = self.max_power * 0.5  # 50% per 15min (aggressive)
        else:
            max_ramp = self.max_power * 0.25  # 25% per 15min (conservative)
        
        for t in range(N - 1):
            constraints.append(cp.abs(P[t+1] - P[t]) <= max_ramp)
        
        # ─────────────────────────────────────────────────────────────
        # SOLVE
        # ─────────────────────────────────────────────────────────────
        
        problem = cp.Problem(
            cp.Maximize(arbitrage - final_penalty),
            constraints
        )
        
        try:
            # Use SCS solver (better for large problems)
            problem.solve(solver=cp.SCS, verbose=False, max_iters=5000)
            
            if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                logger.warning(f"Solver status: {problem.status}")
            
            # Extract results
            power_schedule = P.value if P.value is not None else np.zeros(N)
            soc_schedule = SoC.value if SoC.value is not None else np.ones(N+1) * soc_init * self.capacity
            revenue = float(arbitrage.value) if arbitrage.value is not None else 0
            
            logger.info(f"[OK] Advanced optimization solved")
            logger.info(f"   Revenue: €{revenue:.2f}")
            logger.info(f"   SoC range: {np.min(soc_schedule):.1f} - {np.max(soc_schedule):.1f} kWh")
            logger.info(f"   Power range: {np.min(power_schedule):.1f} - {np.max(power_schedule):.1f} kW")
            
            return {
                'power': power_schedule,
                'soc': soc_schedule,
                'revenue': revenue,
                'status': problem.status,
                'objective_value': problem.value,
                'capacity': self.capacity,
                'max_power': self.max_power,
            }
        
        except Exception as e:
            logger.error(f"[ERROR] Advanced optimization failed: {e}")
            
            return {
                'power': np.zeros(N),
                'soc': np.ones(N + 1) * soc_init * self.capacity,
                'revenue': 0,
                'status': 'FAILED',
                'objective_value': 0,
                'capacity': self.capacity,
                'max_power': self.max_power,
            }


logger.info("[OK] Advanced optimizer module loaded")