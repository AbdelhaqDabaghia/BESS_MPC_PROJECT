"""
Generate simplified CSV with physics features for day-ahead price forecasting.
Output: datetime, date, timestep, hour, minute, price, velocity, acceleration, abs_acceleration, jerk
"""

import pandas as pd
import numpy as np

# Load source data
INPUT_FILE = "c:/Users/dabag/OneDrive/Documents/MPC_RL/BESS_MPC_PROJECT/common/prices_physics_features.csv"
OUTPUT_FILE = "c:/Users/dabag/OneDrive/Documents/MPC_RL/BESS_MPC_PROJECT/common/forecasting_features.csv"

def main():
    # Read the data
    df = pd.read_csv(INPUT_FILE, parse_dates=['datetime'])
    
    # Compute physics features from price
    df['velocity'] = df['price'].diff().fillna(0)
    df['acceleration'] = df['velocity'].diff().fillna(0)
    df['abs_acceleration'] = df['acceleration'].abs()
    df['jerk'] = df['acceleration'].diff().fillna(0)
    
    # Select only the columns needed for forecasting
    output_df = df[[
        'datetime',
        'date', 
        'timestep',
        'hour',
        'minute',
        'price',
        'velocity',
        'acceleration',
        'abs_acceleration',
        'jerk'
    ]].copy()
    
    # Save to CSV
    output_df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"✅ CSV generated: {OUTPUT_FILE}")
    print(f"   Total rows: {len(output_df)}")
    print(f"   Columns: {list(output_df.columns)}")
    print(f"\nFirst 10 rows:")
    print(output_df.head(10).to_string())

if __name__ == "__main__":
    main()
