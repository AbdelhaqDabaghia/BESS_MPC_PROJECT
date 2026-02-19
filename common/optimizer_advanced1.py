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
import logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

class BESSOptimizerMaxCycles:
    """
    BESS Optimizer with:
    - Max number of cycles per day
    - Charge/Discharge efficiencies
    - No simultaneous charge/discharge
    - SOC terminal = SOC initial
    """
    def __init__(self,
                 capacity_mwh=0.9,      # 900 kWh = 0.9 MWh
                 max_power_mw=0.8,      # 800 kW = 0.8 MW
                 eta_charge=0.94,
                 eta_discharge=0.94,
                 dt=0.25,               # 15 min = 0.25 h
                 max_cycles_per_day=3,
                 soc_min=0.2,
                 soc_max=0.8):
        self.capacity = capacity_mwh
        self.Pmax = max_power_mw
        self.eta_c = eta_charge
        self.eta_d = eta_discharge
        self.dt = dt
        self.Nmax = max_cycles_per_day
        self.soc_min = soc_min
        self.soc_max = soc_max

    def optimize(self, price_buy, price_sell, soc_init=0.5):
        """
        Solve daily BESS dispatch optimization
        price_buy, price_sell: arrays of length N (price to buy/sell)
        soc_init: initial SOC
        """
        N = len(price_buy)
        opti = ca.Opti()

        # Decision variables
        c = opti.variable(N)      # charge [MW]
        d = opti.variable(N)      # discharge [MW]
        soc = opti.variable(N+1)  # SOC [0-1]
        b = opti.variable(N)      # binary: 1 if discharging, 0 if charging

        # Objective: maximize profit
        profit = ca.sum1(d * price_sell - c * price_buy) * self.dt
        opti.maximize(profit)

        # Constraints
        # Max cycles (energy throughput proxy)
        charged_energy = ca.fmax(-P, 0) * self.dt
        opti.subject_to(ca.sum1(charged_energy) <= self.max_cycles * self.capacity)
        discharged_energy = ca.fmax(P, 0) * self.dt
        opti.subject_to(ca.sum1(discharged_energy) <= self.max_cycles * self.capacity)

        for i in range(N):
            # SOC dynamics
            opti.subject_to(soc[i+1] == soc[i] + self.eta_c * c[i] * self.dt - d[i] / self.eta_d * self.dt)
            # Power limits
            opti.subject_to(c[i] >= 0)
            opti.subject_to(c[i] <= self.Pmax)
            opti.subject_to(d[i] >= 0)
            opti.subject_to(d[i] <= self.Pmax)
            # No simultaneous charge/discharge
            opti.subject_to(c[i] * (1 - b[i]) == 0)
            opti.subject_to(d[i] * b[i] == 0)
            # SOC bounds
            opti.subject_to(soc[i+1] >= self.soc_min)
            opti.subject_to(soc[i+1] <= self.soc_max)

        # Terminal SOC = initial SOC
        opti.subject_to(soc[N] == soc_init)

        # Max cycles constraint (energy throughput proxy)
        # Total charged energy ≤ Nmax * capacity
        total_charged_energy = ca.sum1(c) * self.dt
        opti.subject_to(total_charged_energy <= self.Nmax * self.capacity)

        # Solver
        opts = {'ipopt.print_level':0, 'print_time':False}
        opti.solver('ipopt', opts)

        # Initial guesses
        opti.set_initial(c, 0.0)
        opti.set_initial(d, 0.0)
        opti.set_initial(soc, soc_init)
        opti.set_initial(b, 0)

        try:
            sol = opti.solve()
            c_opt = np.array(sol.value(c))
            d_opt = np.array(sol.value(d))
            soc_opt = np.array(sol.value(soc))
            b_opt = np.array(sol.value(b))
            revenue = np.sum(d_opt * price_sell - c_opt * price_buy) * self.dt

            logger.info(f"[OK] Optimization solved, revenue: €{revenue:.2f}")
            return {
                'charge': c_opt,
                'discharge': d_opt,
                'soc': soc_opt,
                'binary': b_opt,
                'revenue': revenue
            }

        except Exception as e:
            logger.error(f"[ERROR] Optimization failed: {e}")
            return {
                'charge': np.zeros(N),
                'discharge': np.zeros(N),
                'soc': np.ones(N+1) * soc_init,
                'binary': np.zeros(N),
                'revenue': 0
            }



class AdvancedDayAheadOptimizer:
    """
    Advanced MPC Optimizer using CasADi (CORRECTED - 800 kW)
    with max 3 cycles/day limitation (SOC 0.2 -> 0.8 -> 0.2)
    """
    
    def __init__(self,
                 battery_capacity: float = 900,
                 battery_power: float = 800,
                 efficiency_charge: float = 0.94,
                 efficiency_discharge: float = 0.94,
                 dt: float = 0.25,
                 soc_min: float = 0.2,
                 soc_max: float = 0.8,
                 max_cycles_per_day: int = 3):
        self.n_cycles_max = 3
        self.capacity = battery_capacity
        self.power_max = battery_power
        self.eta_c = efficiency_charge
        self.eta_d = efficiency_discharge
        self.dt = dt
        self.soc_min = soc_min
        self.soc_max = soc_max
        self.max_cycles = max_cycles_per_day
        
        logger.info(f"[OK] Advanced MPC Optimizer initialized (CasADi - 800 kW)")

    def optimize(self, price_forecast: np.ndarray, soc_init: float = 0.5) -> dict:
        T = len(price_forecast)
        prices = np.array(price_forecast, dtype=float)
        
        opti = ca.Opti()
        P = opti.variable(T)       # Power [kW]
        soc = opti.variable(T + 1) # SoC [0-1]
        charged_energy = ca.fmax(-P, 0)  # vecteur des puissances de charge
        total_charged_energy = ca.sum1(charged_energy) * self.dt  # en kWh fraction de capacité
        opti.subject_to(total_charged_energy <= self.n_cycles_max * self.capacity)
        # Revenue
        revenue = ca.sum1(P * prices) * self.dt / 1000
        
        # Objective: maximize revenue (minimize negative)
        opti.minimize(-revenue)
        
        # Constraints
        opti.subject_to(soc[0] == soc_init)
        for t in range(T):
            # Energy balance: SOC decreases if discharging (P>0)
            opti.subject_to(soc[t+1] == soc[t] - P[t] * self.dt / (self.capacity * self.eta_c))
            # Power bounds
            opti.subject_to(P[t] >= -self.power_max)
            opti.subject_to(P[t] <= self.power_max)
        
        # SOC bounds
        opti.subject_to(soc >= self.soc_min)
        opti.subject_to(soc <= self.soc_max)
        
        # ── NEW: LIMIT NUMBER OF CYCLES ──
        # Count SOC crossings to estimate cycles
        # Define "up_cross" = SOC crosses 0.5 upwards, "down_cross" = SOC crosses 0.5 downwards
        # A full cycle: down then up
        crossings = []
        for t in range(T):
            up_cross = ca.fmax(soc[t+1] - 0.5, 0) - ca.fmax(soc[t] - 0.5, 0)
            down_cross = ca.fmax(0.5 - soc[t+1], 0) - ca.fmax(0.5 - soc[t], 0)
            crossings.append(up_cross + down_cross)
        
        # Approximate total cycles ≤ max_cycles
        total_cycles = ca.sum1(ca.fabs(ca.vertcat(*crossings))) / (self.soc_max - self.soc_min)
        opti.subject_to(total_cycles <= self.max_cycles)
        
        # Initial guess
        P_init = np.zeros(T)
        soc_init_guess = np.ones(T + 1) * soc_init
        opti.set_initial(P, P_init)
        opti.set_initial(soc, soc_init_guess)
        
        # Solver
        opts = {'ipopt.print_level': 0, 'print_time': False, 'ipopt.max_iter': 500, 'ipopt.tol': 1e-5}
        opti.solver('ipopt', opts)
        
        try:
            sol = opti.solve()
            P_opt = np.array(sol.value(P)).flatten()
            soc_opt = np.array(sol.value(soc)).flatten()
            revenue_val = np.sum(P_opt * prices * self.dt / 1000)
            
            logger.info(f"[OK] Optimization SOLVED, revenue: €{revenue_val:.2f}")
            return {
                'power': P_opt,
                'soc': soc_opt * self.capacity,
                'revenue': revenue_val,
                'success': True,
                'soc_final': soc_opt[-1]
            }
        except Exception as e:
            logger.error(f"[ERROR] Optimization failed: {e}")
            return {
                'power': np.zeros(T),
                'soc': np.ones(T + 1) * soc_init * self.capacity,
                'revenue': 0,
                'success': False,
                'soc_final': soc_init
            }
# ADVANCED MPC OPTIMIZER with CasADi (CORRECTED - 800 kW)
# ═══════════════════════════════════════════════════════════════════════════════

