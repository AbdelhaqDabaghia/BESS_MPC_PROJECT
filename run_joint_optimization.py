
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from datetime import timedelta
from tqdm import tqdm

from common.scenario_generator import StudentTScenarioGenerator
from common.stochastic_optimizer import StochasticMPC

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_PATH = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\models\lstm_studentt_20260202_163420.pt"
DATA_PATH = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_physics_features.csv"

CONF = {
    'dt': 0.25,      # 15 min
    'capacity': 100.0, # MWh
    'power_max': 50.0, # MW
    'eta_ch': 0.95,
    'eta_dis': 0.95,
    'soc_min': 0.05,
    'soc_max': 0.95,
    'risk_alpha': 0.1,  # CVaR 10%
    'lambda_risk': 20.0 # High penalty for violations
}

N_SCENARIOS = 5
HORIZON = 24 # 6h Lookahead
SIMULATION_STEPS = 48 # Run for 12h

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("="*80)
    print("STOCHASTIC BESS OPTIMIZATION (CasADi + Student-t LSTM)")
    print("="*80)
    
    # 1. Init Components
    print("\n[INIT] Loading Scenario Generator...")
    try:
        generator = StudentTScenarioGenerator(MODEL_PATH)
    except Exception as e:
        print(f"[ERROR] Could not load generator: {e}")
        return

    print("[INIT] Initializing Optimizer...")
    optimizer = StochasticMPC(CONF)
    
    # 2. Load Data
    print(f"[DATA] Loading {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'])
    
    # Select a test period
    # Ensure enough history (96) + Horizon (96) + Simulation (96)
    start_idx = 1000 
    
    # Results storage
    results = {
        'time': [],
        'price_real': [],
        'soc_real': [],
        'soc_plan_mean': [],
        'p_real': [],
        'revenue': [],
        'scenarios_price': [],  # Store snapshots
        'scenarios_soc': []     # Store snapshots
    }
    
    soc_current = 0.5 # Initial SoC
    cumulative_revenue = 0.0
    
    print(f"\n[SIM] Starting Rolling Horizon Simulation ({SIMULATION_STEPS} steps)...")
    
    for t in tqdm(range(SIMULATION_STEPS)):
        current_idx = start_idx + t
        current_time = df.iloc[current_idx]['datetime']
        real_price = df.iloc[current_idx]['price']
        
        # 3. Generate Scenarios
        # History window [t-96 : t]
        history_window = df.iloc[current_idx-96 : current_idx].copy()
        
        try:
            # Generate (N_s, Horizon) scenarios
            price_scenarios = generator.generate_scenarios(history_window, n_scenarios=N_SCENARIOS)
            
            # Make sure first step of scenarios matches/is close to real price?
            # Or trust the model. 
            # In MPC, usually we assume we know the price for t=0 if it's "now".
            # If t=0 is "delivery in 15 mins", it's uncertain.
            # Here we assume standard Receding Horizon: we make decision for t based on forecasts t..t+H
            pass
            
        except Exception as e:
            print(f"[ERROR] Scenario generation failed at step {t}: {e}")
            break
            
        # 4. Solve Optimization
        res = optimizer.solve_optimization(soc_current, price_scenarios)
        
        if res['status'] != 'Optimal':
            print(f"[WARN] Step {t}: Solver failed (Status: {res['status']}). Idling.")
        
        # 5. Apply Decision & Update State
        p_net = res['p_net_0'] # Discharge - Charge (positive = sell)
        
        # Physical constraints check (should be safe from optimizer, but double check)
        p_net = np.clip(p_net, -CONF['power_max'], CONF['power_max'])
        
        # Update SoC (Real Dynamics)
        # Power (+ = Discharge)
        # SoC change = - Power / Capacity (with efficiency)
        if p_net > 0: # Discharging
            delta_soc = -(p_net / CONF['eta_dis']) * CONF['dt'] / CONF['capacity']
        else: # Charging
            delta_soc = -(p_net * CONF['eta_ch']) * CONF['dt'] / CONF['capacity']
            
        soc_next = np.clip(soc_current + delta_soc, 0.0, 1.0) # Physical hard limits
        
        # Revenue
        step_revenue = p_net * real_price * CONF['dt']
        cumulative_revenue += step_revenue
        
        # Store
        results['time'].append(current_time)
        results['price_real'].append(real_price)
        results['soc_real'].append(soc_current)
        results['p_real'].append(p_net)
        results['revenue'].append(cumulative_revenue)
        results['soc_plan_mean'].append(res['soc_trajectory'])
        
        # Snapshot some scenarios for plotting later (e.g. every 24 steps)
        if t % 24 == 0:
            results['scenarios_price'].append(price_scenarios)
            # We don't have soc scenarios easily from optimizer output unless we ask for them.
            # StochasticMPC returns 'soc_trajectory' as mean.
        
        soc_current = soc_next
    
    # ═══════════════════════════════════════════════════════════════════════════
    # VISUALIZATION
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n[PLOT] Generating results..." )
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
    
    times = results['time']
    
    # 1. Prices & Decisions
    ax1 = axes[0]
    ax1.plot(times, results['price_real'], 'k-', label='Real Price')
    ax1.set_ylabel('Price (EUR/MWh)')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    ax1b = ax1.twinx()
    ax1b.fill_between(times, results['p_real'], color='blue', alpha=0.3, label='Power (MW)')
    ax1b.set_ylabel('Power (MW) (+ = Discharge)')
    ax1b.legend(loc='upper right')
    
    # 2. SoC Trajectory
    ax2 = axes[1]
    ax2.plot(times, results['soc_real'], 'r-', linewidth=2, label='Real SoC')
    ax2.axhline(CONF['soc_min'], color='red', linestyle='--', alpha=0.5)
    ax2.axhline(CONF['soc_max'], color='red', linestyle='--', alpha=0.5)
    ax2.set_ylabel('SoC (0-1)')
    ax2.set_ylim(-0.1, 1.1)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Cumulative Revenue
    ax3 = axes[2]
    ax3.plot(times, results['revenue'], 'g-', linewidth=2, label='Cumulative Revenue')
    ax3.set_ylabel('Revenue (EUR)')
    ax3.set_xlabel('Time')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.suptitle(f"Stochastic BESS Optimization (CasADi + Student-t)", fontsize=16)
    plt.tight_layout()
    plt.savefig("simulation_results_casadi.png")
    print("✓ Saved plot to simulation_results_casadi.png")
    
    print(f"\nFinal Revenue: {cumulative_revenue:.2f} EUR")
    print(f"Final SoC: {soc_current:.2f}")

if __name__ == "__main__":
    main()
