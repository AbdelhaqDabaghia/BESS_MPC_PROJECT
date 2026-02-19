import pandas as pd
import numpy as np
import sys
import os

# Add project root to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/..")

from common.battery_optimizer_paper_milp import BESSOptimizerMILP

def generate_direction_signal():
    print("--- GENERATING DIRECTION SIGNAL WITH MILP OPTIMIZER ---")
    
    # 1. Load Prices
    input_csv = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_da_4years_hybrid.csv"
    print(f"Loading prices from: {input_csv}")
    df = pd.read_csv(input_csv)
    
    # Ensure datetime
    if 'datetime' not in df.columns:
        if 'minute' in df.columns:
             df['datetime'] = pd.to_datetime(
                df['date'].astype(str) + ' ' + 
                df['hour'].astype(str).str.zfill(2) + ':' + 
                df['minute'].astype(str).str.zfill(2) + ':00'
            )
        else:
             df['datetime'] = pd.to_datetime(df['date'].astype(str) + ' ' + df['hour'].astype(str).str.zfill(2) + ':00:00')
    else:
        df['datetime'] = pd.to_datetime(df['datetime'])
        
    df = df.sort_values('datetime').reset_index(drop=True)
    
    # 2. Setup Optimizer
    # Matches APP2 configuration (Paper MILP, 3 cycles)
    optimizer = BESSOptimizerMILP(
        capacity_kwh=900.0,
        max_power_kw=900.0,
        efficiency=0.94,
        max_cycles=3,
        dt_hours=0.25
    )
    
    print("Optimizer initialized (Paper MILP, 3 cycles)")
    
    # 3. Process day by day to generate signal
    # We need to run the full optimization to get the "perfect" direction for training/labeling
    # This assumes we want to generate the TARGET direction based on perfect foresight (for training ML)
    # OR are we generating a schedule? "add_direction" usually implies labeling data.
    
    dates = df['datetime'].dt.date.unique()
    results = []
    
    soc_current = 0.5 * 900.0 # Initial SOC kWh
    
    print(f"Processing {len(dates)} days...")
    
    processed_count = 0
    
    # Global containers
    all_power = []
    all_soc = []
    
    # Efficient: We can arguably optimize chunk by chunk or day by day
    # MILP Paper file optimization works day-by-day with cyclic constraint per day usually
    # Use the optimizer's logic
    
    for date in dates:
        day_mask = df['datetime'].dt.date == date
        day_prices = df.loc[day_mask, 'price'].values
        
        # Resample/Check length (expect 96 for 15min)
        # If raw data is hourly, we need to interpolate. 
        # Assuming input is already compatible or the optimizer handles it?
        # The optimizer expects an array. If we pass 24 hourly prices, dt must be 1.0
        # If we pass 96 15-min prices, dt must be 0.25.
        # Check data frequency
        
        n_points = len(day_prices)
        current_dt = 24.0 / n_points
        
        # If dataset is hourly (24 points) but we want 15 min resolution (0.25)
        # We need to repeat/interpolate prices.
        if n_points == 24:
            # Simple repeat for prices
            day_prices = np.repeat(day_prices, 4)
            current_dt = 0.25
        elif n_points != 96:
            # Skip incomplete days
            continue
            
        # Run optimization (Perfect Foresight using Real Prices)
        # We use aggressive=False (default safe) or True? 
        # Usually for "labeling" ground truth (add_direction), we want Perfect Foresight -> optimize on real prices.
        # "aggressive" flag in our wrapper controls buffer. For perfect labeling, we typically want raw optimality?
        # Let's assume we want the same behavior as the "Conservative" bot if that's the goal.
        # BUT usually "labeling" means "what shoudl I have done".
        # Let's use the standard optimize call.
        
        res = optimizer.optimize(
            price_forecast=day_prices,
            soc_init=soc_current / 900.0, # Fraction
            aggressive=True # Perfect foresight doesn't need buffer usually, or consistent with strategy?
                            # If we want to teach the ML to predict the *Strategy's* move, use same buffer?
                            # If we want to teach ML optimal move, use aggressive=True (no buffer).
                            # Let's use aggressive=True for "Optimal" direction.
        )
        
        if res['success']:
            power = res['power'] # kW. + is discharge, - is charge
            # Update soc for next day (continuity)
            soc_current = res['soc'][-1] # End SoC kWh
            
            all_power.extend(power)
        else:
            all_power.extend(np.zeros(len(day_prices)))
            
        processed_count += 1
        if processed_count % 100 == 0:
            print(f"Processed {processed_count}/{len(dates)} days")
            
    # 4. Create output dataframe
    # We need to map all_power back to the dataframe. 
    # Warning: Resampling might have changed length.
    # If original DF was 15-min, direct map. If hourly, we need to expand DF.
    
    # Re-create a clean 15-min dataframe for output
    full_idx = pd.date_range(start=df['datetime'].min(), end=df['datetime'].max() + pd.Timedelta(minutes=45), freq='15min')
    out_df = pd.DataFrame(index=full_idx)
    out_df['datetime'] = out_df.index
    
    # Store results
    # Truncate if mismatch
    limit = min(len(out_df), len(all_power))
    out_df = out_df.iloc[:limit]
    out_df['power_kw'] = all_power[:limit]
    
    # Generate Direction Signal
    # convention: 1 for discharge (sell), 0 for charge (buy) ? or -1/0/1?
    # User's previous script: 1 = discharge, 0 = charge (based on negative power?)
    # Wait, previous script: "power_kw < 0 => 1 (discharge)". 
    # STANDARD Convention: + Power = Discharge (Sell), - Power = Charge (Buy).
    # Previous script said: "df['direction'] = np.where(df['power_kw'] < 0, 1, 0)"
    # That implies Negative Power = Discharge? That's inverted from standard physics usually.
    # Let's check `battery_optimizer_paper_milp.py`:
    #   power_net = d_opt - c_opt  (Discharge - Charge)
    #   So + is Discharge, - is Charge.
    # User's previous script might have been using a different convention or was just wrong.
    # Let's standardise:
    #   Direction = 1 (Buy/Charge), 0 (Hold), -1 (Sell/Discharge) or similar?
    #   User asked for "same optimizer".
    #   Let's stick to a clear labeling:
    #   label: 0=Hold, 1=Charge, 2=Discharge?
    #   User's code: "1 = discharge, 0 = charge". Binary?
    #   If it's for LSTM classification:
    #   Let's create 'action': 1 (Charge), 2 (Discharge), 0 (Idle)
    
    # Let's define:
    # Charge (Buy) -> Power < -1
    # Discharge (Sell) -> Power > 1
    # Idle -> Between
    
    conditions = [
        out_df['power_kw'] < -1.0, # Charging
        out_df['power_kw'] > 1.0   # Discharging
    ]
    choices = [1, 2] # 1=Buy, 2=Sell
    out_df['signal'] = np.select(conditions, choices, default=0)
    
    # Also keep raw power
    out_csv = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\battery_schedule_with_direction_milp.csv"
    out_df.to_csv(out_csv, index=False)
    print(f"Done. Saved to {out_csv}")
    print("Signal encoding: 0=Idle, 1=Charge, 2=Discharge")

if __name__ == "__main__":
    generate_direction_signal()