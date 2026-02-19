# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: common/optimizer_advanced.py
# DESCRIPTION: Optimiseur CasADi CORRIGÉ - High Power 800 kW
# ═══════════════════════════════════════════════════════════════════════════════

import numpy as np
import casadi as ca
import logging
from typing import Dict, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .utils import setup_logging

logger = setup_logging(__name__)


class AdvancedDayAheadOptimizer:
    """
    Advanced Day-Ahead BESS Optimizer using CasADi
    
    CORRECTED VERSION - HIGH POWER (800 kW):
    - SoC changes CORRECTLY based on Power
    - Respects 20-80% bounds
    - Actually optimizes: charge low, discharge high
    - High power for large batteries
    
    Convention:
    P > 0 : Discharge (sell, earn money, SoC↓)
    P < 0 : Charge (buy, spend money, SoC↑)
    """
    
    def __init__(self, capacity_kwh=900, max_power_kw=800):
        """
        Initialize optimizer
        
        Args:
            capacity_kwh: Battery capacity (900 kWh)
            max_power_kw: Max power (800 kW for high performance)
        """
        self.capacity = capacity_kwh  # kWh
        self.max_power = max_power_kw  # kW
        self.dt = 15 / 60  # 15 min in hours = 0.25 h
        self.efficiency = 0.94  # Round-trip efficiency
        
        logger.info(f"[OK] CasADi optimizer (HIGH POWER 800kW): "
                   f"capacity={self.capacity}kWh, max_power={self.max_power}kW")
    
    def optimize(self, price_forecast, pv_forecast=None, demand_forecast=None,
                 soc_init=0.5, soc_final=None, aggressive=True):
        """
        Solve optimization with CasADi (CORRECTED)
        
        Args:
            price_forecast: Electricity prices [EUR/MWh] (96 values)
            pv_forecast: PV generation [kW] (optional)
            demand_forecast: Demand [kW] (optional)
            soc_init: Initial SoC (0-1, e.g., 0.5 = 50%)
            soc_final: IGNORED - SoC is free to move between min/max
            aggressive: Enable aggressive arbitrage mode
        
        Returns:
            dict with power, soc, revenue, details
        """
        
        N = len(price_forecast)
        prices = np.array(price_forecast, dtype=float)
        
        # ─────────────────────────────────────────────────────────────
        # OPTIMIZATION PROBLEM
        # ─────────────────────────────────────────────────────────────
        
        opti = ca.Opti()
        
        # Decision variables
        P = opti.variable(N)           # Power [kW] at each timestep
        soc = opti.variable(N + 1)     # SoC [fraction 0-1] at each timestep
        
        # ─────────────────────────────────────────────────────────────
        # OBJECTIVE: Maximize Revenue
        # ─────────────────────────────────────────────────────────────
        
        # Revenue: sum of (Power * Price * dt)
        # P > 0 (discharge) × high price = HIGH REVENUE ✅
        # P < 0 (charge) × low price = LOW COST ✅
        revenue = ca.sum1(P * prices) * self.dt / 1000  # EUR
        
        if aggressive:
            # Bonus for trading activity (encourage cycling)
            trading_bonus = ca.sum1(ca.fabs(P)) * 0.0001
            total_profit = revenue + trading_bonus
        else:
            total_profit = revenue
        
        # Minimize = negate the profit
        opti.minimize(-total_profit)
        
        # ─────────────────────────────────────────────────────────────
        # CONSTRAINTS
        # ─────────────────────────────────────────────────────────────
        
        # 1. Initial SoC condition
        opti.subject_to(soc[0] == soc_init)
        
        # 2. Energy balance (CORRECT!)
        # soc[t+1] = soc[t] - (Power discharge / efficiency) + (Power charge * efficiency)
        # Simplified: soc[t+1] = soc[t] - P[t] * dt / (capacity * efficiency)
        # 
        # Power convention:
        #   P > 0: discharge, removes energy, SoC decreases
        #   P < 0: charge, adds energy, SoC increases
        for t in range(N):
            # Energy balance with efficiency
            energy_change = P[t] * self.dt / (self.capacity * self.efficiency)
            opti.subject_to(soc[t+1] == soc[t] - energy_change)
        
        # 3. SoC bounds: 20% to 80%
        min_soc = 0.20
        max_soc = 0.80
        
        for t in range(N + 1):
            opti.subject_to(soc[t] >= min_soc)
            opti.subject_to(soc[t] <= max_soc)
        
        # 4. Power bounds: -800 to +800 kW
        for t in range(N):
            opti.subject_to(P[t] >= -self.max_power)  # Max charge rate
            opti.subject_to(P[t] <= self.max_power)   # Max discharge rate
        
        # 5. Power ramp rate (smooth transitions)
        # For high power (800 kW), allow larger ramp rate
        if aggressive:
            max_ramp = self.max_power * 0.4  # 40% per 15min (320 kW)
        else:
            max_ramp = self.max_power * 0.25  # 25% per 15min (200 kW)
        
        for t in range(N - 1):
            opti.subject_to(P[t+1] - P[t] <= max_ramp)
            opti.subject_to(P[t+1] - P[t] >= -max_ramp)
        
        # ─────────────────────────────────────────────────────────────
        # SOLVER SETUP
        # ─────────────────────────────────────────────────────────────
        
        opts = {
            'ipopt.print_level': 0,
            'print_time': False,
            'ipopt.max_iter': 1000,
            'ipopt.tol': 1e-6,
            'ipopt.acceptable_tol': 1e-4
        }
        
        opti.solver('ipopt', opts)
        
        # ─────────────────────────────────────────────────────────────
        # INITIAL GUESS (important for convergence!)
        # ─────────────────────────────────────────────────────────────
        
        price_mean = np.mean(prices)
        price_std = np.std(prices)
        
        # Initial power: proportional to price deviation
        # High price → discharge (+P)
        # Low price → charge (-P)
        P_init = (prices - price_mean) / (price_std + 1e-6) * self.max_power * 0.3
        P_init = np.clip(P_init, -self.max_power, self.max_power)
        
        opti.set_initial(P, P_init)
        opti.set_initial(soc, np.ones(N + 1) * soc_init)
        
        # ─────────────────────────────────────────────────────────────
        # SOLVE
        # ─────────────────────────────────────────────────────────────
        
        try:
            sol = opti.solve()
            
            P_opt = np.array(sol.value(P)).flatten()
            soc_opt = np.array(sol.value(soc)).flatten()
            
            # Calculate revenue
            revenue_val = float(np.sum(P_opt * prices * self.dt / 1000))
            
            logger.info(f"[OK] CasADi optimization SOLVED (800 kW)")
            logger.info(f"   Revenue: €{revenue_val:.2f}")
            logger.info(f"   SoC range: {soc_opt.min()*100:.1f}% - {soc_opt.max()*100:.1f}%")
            logger.info(f"   Power range: {P_opt.min():.1f} - {P_opt.max():.1f} kW")
            
            return {
                'power': P_opt,
                'soc': soc_opt * self.capacity,  # Convert to kWh
                'revenue': revenue_val,
                'status': 'OPTIMAL',
                'objective_value': float(sol.value(revenue)),
                'capacity': self.capacity,
                'max_power': self.max_power,
            }
        
        except Exception as e:
            logger.error(f"[ERROR] CasADi optimization FAILED: {e}")
            
            # Return zero power (do nothing)
            return {
                'power': np.zeros(N),
                'soc': np.ones(N + 1) * soc_init * self.capacity,
                'revenue': 0,
                'status': 'FAILED',
                'objective_value': 0,
                'capacity': self.capacity,
                'max_power': self.max_power,
            }


logger.info("[OK] Advanced optimizer module loaded (CasADi - 800 kW)")


# ═══════════════════════════════════════════════════════════════════════════════
# ADVANCED MPC OPTIMIZER with CasADi (CORRECTED - 800 kW)
# ═══════════════════════════════════════════════════════════════════════════════

class AdvancedMPCOptimizer:
    """
    Advanced MPC Optimizer using CasADi (CORRECTED - 800 kW)
    """
    
    def __init__(self,
                 battery_capacity: float = 900,
                 battery_power: float = 800,
                 efficiency_charge: float = 0.94,
                 efficiency_discharge: float = 0.94,
                 dt: float = 0.25,
                 lambda_cycling: float = 0.5,
                 lambda_soc_var: float = 0.1,
                 alpha_terminal: float = 10.0,
                 soc_target: float = 0.5,
                 soc_min: float = 0.20,
                 soc_max: float = 0.80,
                 ramp_rate: Optional[float] = None,
                 min_spread: float = 2.0,
                 use_variable_efficiency: bool = False):
        
        self.capacity = battery_capacity
        self.power_max = battery_power
        self.eta_c = efficiency_charge
        self.eta_d = efficiency_discharge
        self.dt = dt
        
        self.lambda_cycling = lambda_cycling
        self.lambda_soc_var = lambda_soc_var
        self.alpha_terminal = alpha_terminal
        self.soc_target = soc_target
        
        self.soc_min = soc_min
        self.soc_max = soc_max
        self.ramp_rate = ramp_rate if ramp_rate else battery_power * 0.4  # 40% for 800 kW
        self.min_spread = min_spread
        
        self.use_variable_efficiency = use_variable_efficiency
        
        logger.info(f"[OK] Advanced MPC Optimizer initialized (CasADi - 800 kW)")
    
    def optimize(self,
                 price_forecast: np.ndarray,
                 soc_init: float = 0.5,
                 soc_final: Optional[float] = None,
                 previous_power: float = 0.0,
                 price_stats: Optional[Dict] = None) -> Dict:
        """
        Optimize using CasADi (CORRECTED - 800 kW)
        """
        
        T = len(price_forecast)
        prices = np.array(price_forecast, dtype=float)
        
        if soc_final is None:
            soc_final = self.soc_target
        
        if price_stats is None:
            price_stats = {
                'p20': np.percentile(prices, 20),
                'p80': np.percentile(prices, 80),
                'mean': np.mean(prices),
                'std': np.std(prices)
            }
        
        # ─────────────────────────────────────────────────────────────
        # OPTIMIZATION PROBLEM
        # ─────────────────────────────────────────────────────────────
        
        opti = ca.Opti()
        
        P = opti.variable(T)
        soc = opti.variable(T + 1)
        
        # ─────────────────────────────────────────────────────────────
        # OBJECTIVE
        # ─────────────────────────────────────────────────────────────
        
        # Revenue
        revenue = ca.sum1(P * prices) * self.dt / 1000
        
        # Cycling penalty
        cycling_penalty = self.lambda_cycling * ca.sum1(ca.fabs(P)) * self.dt / 1000
        
        # SoC variation penalty (smaller than in original)
        soc_diff = ca.diff(soc)
        soc_var_penalty = self.lambda_soc_var * ca.sum1(ca.fabs(soc_diff))
        
        # Terminal penalty
        terminal_penalty = self.alpha_terminal * (soc[-1] - soc_final) ** 2
        
        # Maximize profit
        profit = revenue - cycling_penalty - soc_var_penalty - terminal_penalty
        
        opti.minimize(-profit)
        
        # ─────────────────────────────────────────────────────────────
        # CONSTRAINTS
        # ─────────────────────────────────────────────────────────────
        
        # Initial SoC
        opti.subject_to(soc[0] == soc_init)
        
        # Energy balance (CORRECT!)
        for t in range(T):
            energy_change = P[t] * self.dt / (self.capacity * self.eta_c)
            opti.subject_to(soc[t+1] == soc[t] - energy_change)
        
        # SoC bounds: 20% to 80%
        for t in range(T + 1):
            opti.subject_to(soc[t] >= self.soc_min)
            opti.subject_to(soc[t] <= self.soc_max)
        
        # Power bounds: -800 to +800 kW
        for t in range(T):
            opti.subject_to(P[t] >= -self.power_max)
            opti.subject_to(P[t] <= self.power_max)
        
        # Ramp rate: 40% for 800 kW = 320 kW per 15min
        for t in range(T - 1):
            opti.subject_to(P[t+1] - P[t] <= self.ramp_rate)
            opti.subject_to(P[t+1] - P[t] >= -self.ramp_rate)
        
        # ─────────────────────────────────────────────────────────────
        # SOLVER SETUP
        # ─────────────────────────────────────────────────────────────
        
        opts = {
            'ipopt.print_level': 0,
            'print_time': False,
            'ipopt.max_iter': 500,
            'ipopt.tol': 1e-5
        }
        
        opti.solver('ipopt', opts)
        
        # Initial guess
        P_init = (prices - price_stats['mean']) / max(price_stats['std'], 1) * self.power_max * 0.2
        P_init = np.clip(P_init, -self.power_max, self.power_max)
        
        opti.set_initial(P, P_init)
        opti.set_initial(soc, np.ones(T + 1) * soc_init)
        
        # ─────────────────────────────────────────────────────────────
        # SOLVE
        # ─────────────────────────────────────────────────────────────
        
        try:
            sol = opti.solve()
            
            P_opt = np.array(sol.value(P)).flatten()
            soc_opt = np.array(sol.value(soc)).flatten()
            
            revenue = np.sum(P_opt * prices * self.dt / 1000)
            
            return {
                'power': P_opt,
                'soc': soc_opt * self.capacity,
                'revenue': revenue,
                'success': True,
                'metrics': {
                    'energy_charged': np.sum(np.maximum(-P_opt, 0)) * self.dt,
                    'energy_discharged': np.sum(np.maximum(P_opt, 0)) * self.dt,
                    'soc_final': soc_opt[-1],
                }
            }
        
        except Exception as e:
            logger.error(f"[ERROR] MPC optimization failed: {e}")
            return {
                'power': np.zeros(T),
                'soc': np.ones(T + 1) * soc_init * self.capacity,
                'revenue': 0,
                'success': False,
                'metrics': {}
            }


logger.info("[OK] Advanced MPC optimizer module loaded (CasADi - 800 kW)")