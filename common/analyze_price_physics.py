import pandas as pd
import numpy as np
import os

def calculate_price_physics():
    """
    Calculates Price Velocity (1st derivative) and Acceleration (2nd derivative)
    to help the model detect spikes and trends.
    """
    # 1. Paths
    input_path = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_with_forecasts_ML.csv"
    output_path = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_physics_features.csv"
    
    print(f"Loading data from: {input_path}")
    if not os.path.exists(input_path):
        print("Error: Input file not found.")
        return

    df = pd.read_csv(input_path)
    
    # Sort by datetime to ensure derivatives are correct
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df.sort_values('datetime').reset_index(drop=True)

    # 2. Physics Calculations
    print("Calculating Price Physics...")
    
    # Velocity (v) = dp / dt
    df['velocity'] = df['price'].diff().fillna(0)
    
    # Acceleration (a) = dv / dt
    df['acceleration'] = df['velocity'].diff().fillna(0)

    # Jerk (j) = da / dt (3rd derivative)
    df['jerk'] = df['acceleration'].diff().fillna(0)

    # Snap (s) = dj / dt (4th derivative)
    df['snap'] = df['jerk'].diff().fillna(0)
    
    # 3. Optional: Moving Averages of physics
    # Helps smooth the noise
    df['velocity_smooth'] = df['velocity'].rolling(window=4).mean().fillna(0)
    df['accel_smooth'] = df['acceleration'].rolling(window=4).mean().fillna(0)
    df['jerk_smooth'] = df['jerk'].rolling(window=4).mean().fillna(0)
    df['snap_smooth'] = df['snap'].rolling(window=4).mean().fillna(0)

    # 4. Save results
    print(f"Saving enriched data to: {output_path}")
    df.to_csv(output_path, index=False)
    
    # Display snippet
    print("\nSnippet of results:")
    print(df[['price', 'velocity', 'acceleration']].tail(10))
    print("\nPhysics Features generated successfully!")

if __name__ == "__main__":
    calculate_price_physics()
