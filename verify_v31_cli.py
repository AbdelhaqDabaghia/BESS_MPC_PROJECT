import pandas as pd
import numpy as np
# from common.scenario_generator import StudentTScenarioGenerator (Disabled due to Environment DLL errors)
from common.stochastic_optimizer import StochasticMPC
from common.trading_heuristics import TradingHeuristics
from datetime import datetime

# 1. Config
BESS_CONF = {
    'capacity': 10.0,
    'power_max': 5.0,
    'eta_ch': 0.95,
    'eta_dis': 0.95,
    'soc_min': 0.05,
    'soc_max': 0.95,
    'dt': 0.25,
    'lambda_da': 15.0,
    'lambda_deg': 20.0,
    'lambda_ramp': 2.0,
}

# 2. Components
print("Initializing components...")
from mock_scenario_gen import MockScenarioGenerator
sg = MockScenarioGenerator("models/lstm_studentt_20260202_163420.pt")
mpc = StochasticMPC(BESS_CONF)
heuristics = TradingHeuristics(BESS_CONF)

# 3. Data
print("Loading data...")
df = pd.read_csv("intraday_dynamics.csv")
df['datetime'] = pd.to_datetime(df['timestamp'])
df = df.rename(columns={'price': 'price_id'})

target_date = "2025-07-29"
day_mask = df['datetime'].dt.date == pd.to_datetime(target_date).date()
day_indices = df[day_mask].index
start_idx = day_indices[0]

# 4. Simulation
print(f"Running v3.1 Sim for {target_date}...")

# Stage 1: DA
df_context_da = df.iloc[start_idx - 96 : start_idx].copy()
df_context_da['price'] = df.iloc[start_idx - 96 : start_idx]['price_da']
da_scenarios = sg.generate_scenarios(df_context_da, n_scenarios=15)
p_da_targets, hedge_mask = heuristics.get_asymmetric_da_commitment(da_scenarios)
res_da = mpc.solve_optimization(soc_init=0.5, price_scenarios=p_da_targets.reshape(1, -1))
p_da_list = (res_da['p_net_trajectory'] * hedge_mask[:len(res_da['p_net_trajectory'])]).tolist()
p_da_list = (p_da_list + [0.0]*96)[:96]

# Stage 2: ID
soc_real = 0.5
prev_p = 0.0
history = []

for k in range(96):
    idx = start_idx + k
    row = df.iloc[idx]
    
    # V & A
    p_history = df.iloc[max(0, idx-3) : idx+1]['price_id'].values
    velocity = p_history[-1] - p_history[-2] if len(p_history) >= 2 else 0.0
    v_prev = p_history[-2] - p_history[-3] if len(p_history) >= 3 else 0.0
    acceleration = velocity - v_prev
    
    df_context_id = df.iloc[idx - 96 : idx].copy()
    df_context_id['price'] = df_context_id['price_id']
    id_scenarios = sg.generate_scenarios(df_context_id, n_scenarios=10)
    
    trigger = heuristics.check_trade_trigger(
        float(row['price_id']), id_scenarios, soc_real, 
        velocity=velocity, acceleration=acceleration
    )
    
    p_total = 0.0
    if trigger != "NO_TRADE" or abs(p_da_list[k]) > 0.1:
        da_segment = np.array(p_da_list[k : k + 16])
        if len(da_segment) < 16: da_segment = np.pad(da_segment, (0, 16 - len(da_segment)))
        
        res = mpc.solve_optimization(
            soc_init=soc_real, 
            price_scenarios=id_scenarios[:, :16],
            da_commitment=da_segment,
            prev_p=prev_p
        )
        p_total = float(res['p_net_0'])
        
    p_ch = max(0, -p_total); p_dis = max(0, p_total)
    delta_soc = (p_ch * BESS_CONF['eta_ch'] - p_dis / BESS_CONF['eta_dis']) * 0.25 / BESS_CONF['capacity']
    soc_real = np.clip(soc_real + delta_soc, 0, 1)
    
    rev = p_total * float(row['price_id']) * 0.25
    deg = (abs(p_ch) + abs(p_dis)) * 0.25 * BESS_CONF['lambda_deg']
    
    history.append({'rev': rev, 'deg': deg, 'p_net': p_total})
    prev_p = p_total

# 5. Results
reval_price = df.iloc[start_idx : start_idx + 96]['price_id'].mean()
soc_value = (soc_real - 0.5) * BESS_CONF['capacity'] * reval_price
total_pnl = sum(h['rev'] - h['deg'] for h in history) + soc_value
baseline_rev = sum(p_da_list[k] * float(df.iloc[start_idx + k]['price_id']) * 0.25 for k in range(96))

print(f"\n--- Results for {target_date} ---")
print(f"Total realized PnL (incl. reval): €{total_pnl:.2f}")
print(f"Total Degradation Cost: €{sum(h['deg'] for h in history):.2f}")
print(f"Day-Ahead Baseline: €{baseline_rev:.2f}")
print(f"ALPHA: €{total_pnl - baseline_rev:.2f}")
print(f"Final SoC: {soc_real*100:.1f}%")
print(f"Total Dispatch Churn: {sum(abs(h['p_net']) for h in history)*0.25/BESS_CONF['capacity']:.2f} cycles")
