
import casadi as ca
import numpy as np
import logging

logger = logging.getLogger(__name__)

class BESSOptimizerFormal:
    """
    Formal BESS Optimizer using CasADi.
    Implements the exact formulation provided by the user.
    
    Problem Formulation:
    max sum(p_sell[i] * d[i] - p_buy[i] * c[i]) * dt
    
    s.t.
    1) SoC[i+1] = SoC[i] + eta_c * c[i] * dt - (1/eta_d) * d[i] * dt
    2) 0 <= c[i], d[i] <= P_max
    3) c[i] * d[i] = 0 (Enforced via penalty/structure to avoid MIXED INTEGER)
    4) sum(c[i] * dt) <= N_cycles * Capacity (Throughput limit)
    5) SoC[N] = SoC[0]
    
    Plus:
    - SoC constraints: 0 <= SoC[i] <= Capacity
    - Initial position handling (optional ref to Eq 7-8, but we focus on the core dispatch here first)
    """
    
    def __init__(self,
                 capacity_kwh: float = 900.0,
                 max_power_kw: float = 900.0,
                 efficiency: float = 0.94,  # Round trip, or one-way? User said eta+, eta-. Usually eta = sqrt(round_trip)
                 max_cycles: int = 3,
                 dt_hours: float = 0.25):
        
        self.capacity = capacity_kwh
        self.P_max = max_power_kw
        
        # User defined eta+ and eta-. If single efficiency given, assume eta+ = eta- = sqrt(eff)
        # If the input efficiency is 0.94 (94%), usually means roundtrip.
        # But commonly in tools we pass the one-way efficiency or round-trip.
        # Let's assume the standard: if 0.94 provided, it's round-trip.
        self.eta_c = np.sqrt(efficiency)
        self.eta_d = np.sqrt(efficiency)
        
        self.N_max = max_cycles
        self.dt = dt_hours
        
        # SoC limits (user didn't explicitly specify, but implied by Capacity)
        # Usually we want 0-100% or user specific. We'll stick to 0-Capacity for the formulation variables.
        self.soc_min = 0.0
        self.soc_max = self.capacity
        
    def optimize(self, price_forecast: np.ndarray, soc_init: float = 0.5, **kwargs) -> dict:
        """
        Solve the dispatch problem.
        
        Args:
            price_forecast: Array of prices (assumed p_buy = p_sell = price for now, unless specific spread provided)
            soc_init: Initial SoC fraction (0-1)
            
        Returns:
            Dictionary with resulting schedule and metrics.
        """
        # Prepare data
        prices = np.array(price_forecast).flatten()
        N = len(prices)
        
        # Prices: Simplification p_buy = p_sell = prices
        # In detailed model, we might have spread. 
        p_buy = prices
        p_sell = prices
        
        # Initial SoC in kWh
        soc_init_kwh = soc_init * self.capacity
        
        # Setup CasADi
        opti = ca.Opti()
        
        # -- Variables --
        c = opti.variable(N)       # Charging power [kW]
        d = opti.variable(N)       # Discharging power [kW]
        soc = opti.variable(N+1)   # State of charge [kWh]
        
        # -- Objective --
        # Maximize Revenue: sum(p_sell * d - p_buy * c) * dt
        revenue_terms = []
        for i in range(N):
            revenue_terms.append(p_sell[i] * d[i] - p_buy[i] * c[i])
        
        objective = ca.sum1(ca.vertcat(*revenue_terms)) * self.dt / 1000.0
        
        # Add regularization to discourage simultaneous charge/discharge (Soft constraint for Eq 3)
        # Small penalty on activity: - eps * (c + d)^2 or similar.
        # Use small value to not distort profit.
        eps = 1e-4
        regularization = eps * ca.sum1(c**2 + d**2)
        
        opti.minimize(-(objective - regularization)) # Minimize negative profit
        
        # -- Constraints --
        
        # 1. SoC Dynamics (Eq 1)
        for i in range(N):
            # SoCi+1 = SoCi + eta+ * ci * dt - (1/eta-) * di * dt
            # Note: User formulation has (1/eta-) for discharge.
            # Standard physics: SoC decreases by d*dt / eta_d because we need to drain MORE from battery to deliver d.
            # User Eq 1: SoCi+1 = SoCi + eta+ * c * dt - 1/eta- * d * dt. Correct.
            
            delta_soc = (self.eta_c * c[i] - (1/self.eta_d) * d[i]) * self.dt
            opti.subject_to(soc[i+1] == soc[i] + delta_soc)
        
        # 2. Power Limits (Eq 2)
        opti.subject_to(c >= 0)
        opti.subject_to(c <= self.P_max)
        opti.subject_to(d >= 0)
        opti.subject_to(d <= self.P_max)
        
        # 3. Simultaneity (Eq 3)
        # Handled by regularization + economic optimality (usually)
        # Hard constraint c*d=0 is non-convex.
        
        # 4. Cycle Limit (Eq 4)
        # sum(P_dis(t) * dt) / E_nom <= N_cycles_max
        total_discharged_energy = ca.sum1(d) * self.dt
        opti.subject_to(total_discharged_energy <= self.N_max * self.capacity)
        
        # 5. Cyclic Condition (Eq 5)
        # SoC_N = SoC_0
        opti.subject_to(soc[N] == soc[0])
        
        # Initial Condition
        opti.subject_to(soc[0] == soc_init_kwh)
        
        # Capacity Bounds
        opti.subject_to(soc >= self.soc_min)
        opti.subject_to(soc <= self.soc_max)
        
        # -- Solver Config --
        opts = {
            'ipopt.print_level': 0,
            'print_time': False,
            'ipopt.tol': 1e-6,
            'ipopt.max_iter': 1000
        }
        opti.solver('ipopt', opts)
        
        # -- Solve --
        try:
            sol = opti.solve()
            
            # Extract results
            c_val = sol.value(c)
            d_val = sol.value(d)
            soc_val = sol.value(soc)
            revenue_val = sol.value(objective)
            
            # Calculate net power for interface (+ = discharge, - = charge)
            power_net = d_val - c_val
            
            # Calculate cycles executed
            charged_sum = np.sum(c_val) * self.dt
            cycles_executed = charged_sum / self.capacity
            
            # Create analysis dict
            analysis = {
                'cycles_executed': cycles_executed,
                'revenue': revenue_val,
                'price_min': np.min(prices),
                'price_max': np.max(prices),
                'success': True
            }
            
            return {
                'power': power_net,
                'soc': soc_val, # kWh
                'revenue': revenue_val,
                'cycles': cycles_executed,
                'success': True,
                'analysis': analysis,
                'debug': {
                    'c': c_val,
                    'd': d_val
                }
            }
            
        except Exception as e:
            logger.error(f"Optimization failed: {e}")
            # Return strict failure fallback
            return {
                'power': np.zeros(N),
                'soc': np.full(N+1, soc_init_kwh),
                'revenue': 0.0,
                'cycles': 0.0,
                'success': False,
                'analysis': {'error': str(e)}
            }
