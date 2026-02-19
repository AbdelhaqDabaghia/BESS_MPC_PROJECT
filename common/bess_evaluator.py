#!/usr/bin/env python3
"""
BESS Performance Evaluator
Tests various configurations:
- Durations: 1h, 2h, 4h
- Cycle Limits: 1, 2, 3, 4 cycles/day
"""

import numpy as np
import pandas as pd
import os
from common.optimizer_formal import BESSOptimizerFormal
from datetime import datetime

BASE_DIR = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT"
PRICE_CSV = os.path.join(BASE_DIR, r"common\prices_physics_features.csv")

def run_evaluation():
    # 1. Load Data
    print(f"Loading prices from {PRICE_CSV}...")
    df = pd.read_csv(PRICE_CSV)
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime').reset_index(drop=True)
    
    # Target period from Arxiv paper 2510.01956
    start_date = '2024-06-14'
    end_date = '2025-07-01'
    df = df[(df.datetime >= start_date) & (df.datetime <= end_date)].copy()
    
    n_days = len(df) // 96
    print(f"Dataset Period: {start_date} to {end_date} ({n_days} days)")
    
    durations = [1, 2, 4] # hours
    cycle_limits = [1, 2, 3, 4]
    p_max = 1000.0 # 1 MW fixed
    
    results = []
    
    print("\n[START] Starting BESS Evaluation (Sample: 30 days)")
    print("-" * 50)
    
    for duration in durations:
        capacity = p_max * duration # Duration = Capacity / Pmax
        for n_cycles in cycle_limits:
            print(f"Testing: {duration}h battery | Limit: {n_cycles} cycles/day...")
            
            optimizer = BESSOptimizerFormal(
                capacity_kwh=capacity,
                max_power_kw=p_max,
                max_cycles=n_cycles,
                efficiency=0.94
            )
            
            daily_profits = []
            
            # Split into days
            for day in range(n_days):
                day_data = df.iloc[day*96 : (day+1)*96]
                prices = day_data['price'].values
                
                res = optimizer.optimize(prices, soc_init=0.5)
                if res['success']:
                    # User requested results in €/day/MW (our Pmax is 1MW)
                    daily_profits.append(res['revenue'])
            
            # Calculate Annual Profit (€/kW/year)
            total_period_revenue = np.sum(daily_profits)
            annual_profit_per_kw = (total_period_revenue / n_days * 365) / 1000.0 if n_days > 0 else 0
            
            results.append({
                'duration_h': duration,
                'max_cycles': n_cycles,
                'avg_profit_day': np.mean(daily_profits) if daily_profits else 0,
                'annual_profit_kw': annual_profit_per_kw
            })

    # 2. Process Results
    res_df = pd.DataFrame(results)
    
    # Calculate Marginal Profit
    res_df['marginal_profit'] = 0.0
    for dur in durations:
        mask = res_df['duration_h'] == dur
        profits = res_df.loc[mask, 'avg_profit_day'].values
        marginals = np.diff(profits, prepend=0)
        res_df.loc[mask, 'marginal_profit'] = marginals

    # 3. Print Report
    print("\n" + "="*70)
    print(f" BESS PERFORMANCE EVALUATION REPORT (Arxiv Period: 2024-2025) ")
    print("="*70)
    print(f"{'Duration':<10} | {'Cycles':<8} | {'Daily (€/MW)':<12} | {'Annual (€/kW)':<15}")
    print("-" * 70)
    
    for _, row in res_df.iterrows():
        print(f"{int(row['duration_h']):>8}h | {int(row['max_cycles']):>8} | {row['avg_profit_day']:>12.2f} | {row['annual_profit_kw']:>15.2f}")
    
    print("\n" + "="*70)
    print("ANALYSIS & EXPLANATIONS")
    print("="*70)
    print("1. Why shorter batteries (1h) often yield higher €/MW/day?")
    print("   Answer: A 1h battery can be fully cycled more easily in small volatility windows.")
    print("   If a price spike lasts only 1 hour, a 1h battery captures 1MWh per MW of capacity.")
    print("   A 4h battery only captures 0.25MWh per MW of capacity during that same 1h window.")
    print("   Consequently, the 1h battery extracts more value FROM ITS RATING than a longer one.")
    
    print("\n2. Why profit gains saturate as cycles increase?")
    print("   Answer: Arbitrage relies on price spreads. The first cycle captures the largest")
    print("   spread of the day. Subsequent cycles must target smaller and smaller spreads.")
    print("   Eventually, the spread becomes smaller than the round-trip efficiency losses,")
    print("   making additional cycles unprofitable regardless of the limit.")

if __name__ == "__main__":
    run_evaluation()
