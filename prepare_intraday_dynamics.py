
import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
import os

def prepare_data(input_path="simulation_data_4y.csv", output_path="intraday_dynamics.csv"):
    if not os.path.exists(input_path):
        input_path = "simulation_data_real.csv"
        print(f"Warning: 4y data not found, using {input_path}")

    df = pd.read_csv(input_path)
    
    # Identify price column
    p_col = 'price_id' if 'price_id' in df.columns else 'price'
    if p_col not in df.columns:
        print(f"Error: Price column not found. Columns: {df.columns}")
        return

    print(f"Calculating Continuous Dynamics for: {p_col}")
    
    # To avoid the 'zero acceleration' issue from linear interpolation,
    # we apply a Savitzky-Golay filter which smooths the price and
    # provides better derivatives.
    # Window size 7 (~1h45 at 15min) and poly order 3
    window = 11 
    poly = 3
    
    # Smooth Price
    df['price_smooth'] = savgol_filter(df[p_col], window, poly)
    
    # 1. Velocity (dV/dt)
    # Savitzky-Golay can also compute derivatives directly
    df['velocity'] = savgol_filter(df[p_col], window, poly, deriv=1, delta=0.25)
    
    # 2. Acceleration (d2V/dt2)
    df['acceleration'] = savgol_filter(df[p_col], window, poly, deriv=2, delta=0.25)
    
    # Clean up
    df = df.fillna(0)
    
    df.to_csv(output_path, index=False)
    print(f"✅ Success! Saved {len(df)} rows to {output_path}")
    print("\nSample (Last 5 rows):")
    print(df[[p_col, 'velocity', 'acceleration']].tail())

if __name__ == "__main__":
    prepare_data()
