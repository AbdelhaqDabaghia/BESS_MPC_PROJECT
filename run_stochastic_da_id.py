
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from common.scenario_generator import StudentTScenarioGenerator
from common.stochastic_optimizer import StochasticMPC
from common.trading_heuristics import TradingHeuristics
import torch
import os

# ---------------------------------------------------------------------------
# CONFIGURATION (PnL-DRIVEN)
# ---------------------------------------------------------------------------
CONF = {
    'capacity': 10.0,
    'power_max': 5.0,
    'eta_ch': 0.95,
    'eta_dis': 0.95,
    'soc_min': 0.05,
    'soc_max': 0.95,
    'dt': 0.25,
    'risk_alpha': 0.1,
    'lambda_risk': 25.0,  # Base risk
    'margin_multiplier': 2.0, # Require 2x cost coverage to trade
}

DATA_PATH = "intraday_dynamics.csv" 
MODEL_PATH = "models/lstm_studentt_20260202_163420.pt"
DYNAMICS_MODEL_PATH = "models/id_dynamics_lstm.pt"
SIM_STEPS = 96        
N_SCENARIOS = 15

# [DynamicsForecaster wrapper omitted for brevity, logic remains same as v2.1]
# ... (Assuming it's available or imported) ...
# For the sake of a clean script, I'll include it or keep it as-is.

class DynamicsForecaster:
    """Inference wrapper for the (Price, Velocity, Acceleration) LSTM."""
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.config = checkpoint['config']
        self.scaler = checkpoint['scaler']
        from train_id_dynamics_lstm import DynamicsLSTM
        self.model = DynamicsLSTM(
            input_size=self.config['input_size'],
            hidden_size=self.config['hidden_size'],
            num_layers=self.config['num_layers']
        ).to(self.device).eval()
        self.model.load_state_dict(checkpoint['model_state_dict'])

    def predict_next(self, df_history):
        p_col = 'price_id' if 'price_id' in df_history.columns else 'price'
        vals = df_history[[p_col, 'velocity', 'acceleration']].tail(self.config['seq_length']).values
        scaled = self.scaler.transform(vals)
        x_tensor = torch.FloatTensor(scaled).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred_s = self.model(x_tensor).cpu().numpy().flatten()[0]
        dummy = np.zeros((1, 3)); dummy[0, 0] = pred_s
        return float(self.scaler.inverse_transform(dummy)[0, 0])

def run_simulation():
    print(f"--- BESS Trading Desk v3.0 (PnL-Driven) ---")
    
    # 1. Load & Standardize
    df = pd.read_csv(DATA_PATH)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    if 'price' in df.columns and 'price_id' not in df.columns:
        df = df.rename(columns={'price': 'price_id'})
    df['hour'] = df['timestamp'].dt.hour
    df['datetime'] = df['timestamp']

    start_idx = 10000 
    sim_df = df.iloc[start_idx : start_idx + SIM_STEPS + 96].copy()
    
    # 2. Components
    gen = StudentTScenarioGenerator(MODEL_PATH)
    dyn = DynamicsForecaster(DYNAMICS_MODEL_PATH)
    heur = TradingHeuristics(CONF)
    mpc = StochasticMPC(CONF)
    
    # -----------------------------------------------------------------------
    # STAGE 1: ASYMMETRIC DA COMMITMENT
    # -----------------------------------------------------------------------
    print("\n[DA] Generating Asymmetric Quarter-Hedge...")
    df_context_da = df.iloc[start_idx - 96 : start_idx].copy()
    df_context_da['price'] = df_context_da['price_da']
    
    da_scenarios = gen.generate_scenarios(df_context_da, n_scenarios=20)
    # Strategy: Only hedge if prices are extreme
    p_da_targets, hedge_mask = heur.get_asymmetric_da_commitment(da_scenarios)
    
    # Solve for physical commitment given targets
    # (StochasticMPC is flexible enough to handle p_da_targets as the price or as reference)
    # Actually, in this setup, we optimize against the target prices to find the P_da power schedule
    res_da = mpc.solve_optimization(soc_init=0.5, price_scenarios=p_da_targets.reshape(1, -1))
    
    if res_da['status'] == 'Optimal':
        p_da_schedule = res_da['p_net_trajectory']
        # We only KEEP the power commitment where the hedge was active
        p_da_schedule = p_da_schedule * hedge_mask[:len(p_da_schedule)]
    else:
        p_da_schedule = np.zeros(96)
        
    p_da_list = (p_da_schedule.tolist() + [0.0]*96)[:SIM_STEPS]

    # -----------------------------------------------------------------------
    # STAGE 2: PnL-TRIGGERED INTRADAY
    # -----------------------------------------------------------------------
    print("\n[ID] Rolling Horizon with Opportunity Filter...")
    soc_real = 0.5
    results = []
    
    for k in tqdm(range(SIM_STEPS)):
        current_time = sim_df['timestamp'].iloc[k]
        df_context_id = df.iloc[start_idx + k - 96 : start_idx + k].copy()
        
        # 1. Signals
        price_now = float(sim_df['price_id'].iloc[k])
        price_next_pred = dyn.predict_next(df_context_id)
        
        # 2. Trigger Check
        # We only solve the complex MPC if we have a reason to move
        # (Otherwise we stay in 'DA-Following' or 'Idle' mode)
        trigger = heur.check_trade_trigger(price_now, np.array([[price_next_pred]]), soc_real)
        
        if trigger == "NO_TRADE" and abs(p_da_list[k]) < 0.1:
            # Idle Step - Save Cycles
            p_total = 0.0
            status = "Idle (Filter)"
        else:
            # Solve MPC
            df_gen_id = df_context_id.copy(); df_gen_id['price'] = df_gen_id['price_id']
            id_scenarios = gen.generate_scenarios(df_gen_id, n_scenarios=N_SCENARIOS)
            id_scenarios[0, 0] = price_next_pred
            
            # Dynamic Risk
            mpc.config['lambda_risk'] = heur.get_dynamic_risk_penalty(price_now, df_context_id['price_id'].values)
            
            da_segment = np.array(p_da_list[k : k + 96])
            if len(da_segment) < 96: da_segment = np.pad(da_segment, (0, 96 - len(da_segment)))
            
            res = mpc.solve_optimization(soc_init=soc_real, price_scenarios=id_scenarios, da_commitment=da_segment)
            p_total = float(res['p_net_0'])
            status = res['status']
            
        # Update
        p_ch = max(0, -p_total); p_dis = max(0, p_total)
        delta_soc = (p_ch * CONF['eta_ch'] - p_dis / CONF['eta_dis']) * CONF['dt'] / CONF['capacity']
        soc_real = np.clip(soc_real + delta_soc, 0, 1)
        
        results.append({
            'timestamp': current_time,
            'price_id': price_now,
            'p_da': p_da_list[k],
            'p_total': p_total,
            'trigger': trigger,
            'soc': soc_real,
            'rev': p_total * price_now * CONF['dt']
        })

    res_df = pd.DataFrame(results)
    print(f"\nFinal Desk PnL: {res_df['rev'].sum():8.2f} EUR")
    res_df.to_csv("simulation_results_pnl_v3.csv", index=False)

if __name__ == "__main__":
    run_simulation()
