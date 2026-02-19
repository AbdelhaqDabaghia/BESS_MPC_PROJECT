
import casadi as ca
import numpy as np

class StochasticMPC:
    def __init__(self, config):
        self.config = config
        self.dt = config.get('dt', 0.25) # 15 min
        self.cap = config.get('capacity', 10.0)
        self.p_max = config.get('power_max', 5.0)
        self.eta_ch = config.get('eta_ch', 0.95)
        self.eta_dis = config.get('eta_dis', 0.95)
        
        self.soc_min = config.get('soc_min', 0.05)
        self.soc_max = config.get('soc_max', 0.95)
        
        # v3.1 Calibrations
        self.lambda_da = config.get('lambda_da', 15.0)    
        self.lambda_deg = config.get('lambda_deg', 20.0)  
        self.lambda_ramp = config.get('lambda_ramp', 2.0) 
        self.lambda_risk = config.get('lambda_risk', 50.0) 
        
        self.solver_opts = {
            'ipopt.print_level': 0, 
            'print_time': 0,
            'ipopt.tol': 1e-4,
            'ipopt.max_iter': 100
        }

    def solve_optimization(self, soc_init, price_scenarios, da_commitment=None, prev_p=0.0):
        N_s, H = price_scenarios.shape
        opti = ca.Opti()
        
        # Variables
        p_ch = opti.variable(N_s, H)
        p_dis = opti.variable(N_s, H)
        soc = opti.variable(N_s, H+1)
        soc_under = opti.variable(N_s, H+1)
        soc_over = opti.variable(N_s, H+1)
        
        # Parameters
        da_power = opti.parameter(H)
        if da_commitment is not None:
            opti.set_value(da_power, da_commitment)
        else:
            opti.set_value(da_power, np.zeros(H))
            
        p_prices = opti.parameter(N_s, H)
        opti.set_value(p_prices, price_scenarios)

        # Initial State
        opti.subject_to(soc[:, 0] == soc_init)
        
        # Non-Anticipativity for t=0
        for s in range(1, N_s):
            opti.subject_to(p_ch[s, 0] == p_ch[0, 0])
            opti.subject_to(p_dis[s, 0] == p_dis[0, 0])
            
        obj = 0
        p_net_prev = ca.vertcat(*([prev_p] * N_s))

        for t in range(H):
            p_net = p_dis[:, t] - p_ch[:, t]
            throughput = p_ch[:, t] + p_dis[:, t]
            
            opti.subject_to(p_ch[:, t] >= 0)
            opti.subject_to(p_ch[:, t] <= self.p_max)
            opti.subject_to(p_dis[:, t] >= 0)
            opti.subject_to(p_dis[:, t] <= self.p_max)
            
            delta_soc = (p_ch[:, t] * self.eta_ch - p_dis[:, t] / self.eta_dis) * self.dt / self.cap
            opti.subject_to(soc[:, t+1] == soc[:, t] + delta_soc)
            
            opti.subject_to(soc_under[:, t+1] >= self.soc_min - soc[:, t+1])
            opti.subject_to(soc_under[:, t+1] >= 0)
            opti.subject_to(soc_over[:, t+1] >= soc[:, t+1] - self.soc_max)
            opti.subject_to(soc_over[:, t+1] >= 0)
            
            opti.subject_to(soc[:, t+1] >= 0)
            opti.subject_to(soc[:, t+1] <= 1)

            # Sum terms over scenarios
            profit_t = ca.dot(p_prices[:, t], p_net) * self.dt
            tracking_t = self.lambda_da * ca.sumsqr(p_net - da_power[t]) * self.dt
            deg_t = self.lambda_deg * ca.sum1(throughput) * self.dt
            ramp_t = self.lambda_ramp * ca.sumsqr(p_net - p_net_prev)
            risk_t = self.lambda_risk * ca.sum1(soc_under[:, t+1] + soc_over[:, t+1])
            
            obj += (-profit_t + tracking_t + deg_t + ramp_t + risk_t)
            p_net_prev = p_net

        # Terminal Revaluation (Energy * avg_future_price)
        avg_price_last = ca.sum1(p_prices[:, -1]) / N_s
        terminal_val = ca.sum1(soc[:, H]) * (self.cap * avg_price_last)
        
        opti.minimize((obj - terminal_val) / N_s)
        
        opti.solver('ipopt', self.solver_opts)
        
        try:
            sol = opti.solve()
            
            p_net_traj = sol.value(p_dis - p_ch) 
            soc_traj = sol.value(soc) 
            
            return {
                'status': 'Optimal',
                'p_ch_0': float(sol.value(p_ch[0, 0])),
                'p_dis_0': float(sol.value(p_dis[0, 0])),
                'p_net_0': float(sol.value(p_dis[0, 0] - p_ch[0, 0])),
                'p_net_trajectory': np.mean(p_net_traj, axis=0) if N_s > 1 else p_net_traj,
                'soc_trajectory': np.mean(soc_traj, axis=0) if N_s > 1 else soc_traj,
                'expected_profit': float(np.mean(np.sum(p_net_traj * price_scenarios * self.dt, axis=1 if N_s > 1 else 0))),
                'expected_deg_cost': float(np.mean(np.sum((sol.value(p_ch) + sol.value(p_dis)) * self.dt * self.lambda_deg, axis=1 if N_s > 1 else 0)))
            }
        except Exception as e:
            print(f"[MPC] Solver failed: {e}")
            return {
                'status': 'Failed',
                'p_ch_0': 0.0,
                'p_dis_0': 0.0,
                'p_net_0': 0.0,
                'p_net_trajectory': np.zeros(H),
                'soc_trajectory': np.full(H+1, soc_init),
                'expected_profit': 0.0,
                'expected_deg_cost': 0.0
            }
