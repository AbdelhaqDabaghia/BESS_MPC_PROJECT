import pandas as pd
import numpy as np
from scipy.optimize import linprog
import warnings
warnings.filterwarnings('ignore')

# Battery parameters
MAX_POWER = 900  # kW
CAPACITY = 900  # kWh
TIMESTEPS_PER_DAY = 96
DT = 0.25  # 15 minutes = 0.25 hours
INITIAL_SOC = 0.50  # 50%
SOC_MIN = 0.20  # 20%
SOC_MAX = 0.80  # 80%
EFFICIENCY = 1.0  # 100%

def optimize_daily_schedule(prices):
    """
    Optimize battery schedule for a single day using linear programming.
    
    Args:
        prices: Array of 96 prices (€/MWh or $/MWh) for the day
    
    Returns:
        power_schedule: Array of 96 power values (kW), positive = charging, negative = discharging
        soc_schedule: Array of 97 SOC values (fraction), including initial SOC
        revenue: Total daily revenue
    """
    n = len(prices)
    
    # Decision variables: [p_charge_0, ..., p_charge_95, p_discharge_0, ..., p_discharge_95]
    # Total: 2*n variables
    
    # Objective: maximize revenue = sum(price_t * p_discharge_t * DT) - sum(price_t * p_charge_t * DT)
    # For linprog (minimization), we negate the objective
    c = np.concatenate([prices * DT, -prices * DT])  # [charge costs, -discharge revenues]
    
    # Inequality constraints: A_ub @ x <= b_ub
    A_ub = []
    b_ub = []
    
    # 1. Power limits: 0 <= p_charge_t <= MAX_POWER and 0 <= p_discharge_t <= MAX_POWER
    # These are handled by bounds
    
    # 2. SOC limits: SOC_MIN <= SOC_t <= SOC_MAX for all t
    # SOC_t = SOC_0 + sum_{i=0}^{t-1} (p_charge_i - p_discharge_i) * DT / CAPACITY
    
    for t in range(1, n + 1):
        # Lower bound: SOC_t >= SOC_MIN
        # SOC_0 + sum (p_charge - p_discharge) * DT / CAPACITY >= SOC_MIN
        # -sum (p_charge - p_discharge) * DT / CAPACITY <= SOC_0 - SOC_MIN
        row = np.zeros(2 * n)
        row[:t] = -DT / CAPACITY  # p_charge coefficients
        row[n:n+t] = DT / CAPACITY  # p_discharge coefficients
        A_ub.append(row)
        b_ub.append(INITIAL_SOC - SOC_MIN)
        
        # Upper bound: SOC_t <= SOC_MAX
        # SOC_0 + sum (p_charge - p_discharge) * DT / CAPACITY <= SOC_MAX
        # sum (p_charge - p_discharge) * DT / CAPACITY <= SOC_MAX - SOC_0
        row = np.zeros(2 * n)
        row[:t] = DT / CAPACITY  # p_charge coefficients
        row[n:n+t] = -DT / CAPACITY  # p_discharge coefficients
        A_ub.append(row)
        b_ub.append(SOC_MAX - INITIAL_SOC)
    
    A_ub = np.array(A_ub)
    b_ub = np.array(b_ub)
    
    # Bounds: 0 <= p_charge_t <= MAX_POWER, 0 <= p_discharge_t <= MAX_POWER
    bounds = [(0, MAX_POWER)] * (2 * n)
    
    # Solve
    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    
    if not result.success:
        print(f"Optimization failed: {result.message}")
        return np.zeros(n), np.full(n + 1, INITIAL_SOC), 0.0
    
    # Extract solution
    p_charge = result.x[:n]
    p_discharge = result.x[n:]
    
    # Net power (positive = charging, negative = discharging)
    power_schedule = p_charge - p_discharge
    
    # Calculate SOC schedule
    soc_schedule = np.zeros(n + 1)
    soc_schedule[0] = INITIAL_SOC
    for t in range(n):
        soc_schedule[t + 1] = soc_schedule[t] + power_schedule[t] * DT / CAPACITY
    
    # Calculate revenue (negative cost = revenue)
    revenue = -result.fun
    
    return power_schedule, soc_schedule, revenue


def process_data(file_path):
    """
    Process the 4-year data and optimize for each day.
    """
    print("Loading data...")
    df = pd.read_csv(file_path)
    
    # Display basic information
    print(f"\nData shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nFirst few rows:")
    print(df.head(10))
    
    # Try to identify the datetime and price columns
    datetime_col = None
    price_col = None
    
    for col in df.columns:
        col_lower = col.lower()
        if 'date' in col_lower or 'time' in col_lower:
            datetime_col = col
        elif 'price' in col_lower or 'value' in col_lower or 'euro' in col_lower or 'mwh' in col_lower:
            price_col = col
    
    if datetime_col is None:
        # Assume first column is datetime
        datetime_col = df.columns[0]
    
    if price_col is None:
        # Assume second column or last column is price
        price_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
    
    print(f"\nUsing datetime column: {datetime_col}")
    print(f"Using price column: {price_col}")
    
    # Parse datetime
    df['datetime'] = pd.to_datetime(df[datetime_col])
    df['price'] = pd.to_numeric(df[price_col], errors='coerce')
    
    # Sort by datetime
    df = df.sort_values('datetime').reset_index(drop=True)
    
    # Extract date
    df['date'] = df['datetime'].dt.date
    
    # Group by date
    print("\nOptimizing daily schedules...")
    results = []
    
    dates = df['date'].unique()
    total_days = len(dates)
    
    for i, date in enumerate(dates):
        if (i + 1) % 100 == 0:
            print(f"Processing day {i + 1}/{total_days}...")
        
        day_data = df[df['date'] == date].copy()
        
        # Check if we have exactly 96 timesteps
        if len(day_data) != TIMESTEPS_PER_DAY:
            print(f"Warning: Day {date} has {len(day_data)} timesteps instead of {TIMESTEPS_PER_DAY}. Skipping.")
            continue
        
        prices = day_data['price'].values
        
        # Check for missing prices
        if np.any(np.isnan(prices)):
            print(f"Warning: Day {date} has missing prices. Skipping.")
            continue
        
        # Optimize
        power_schedule, soc_schedule, revenue = optimize_daily_schedule(prices)
        
        # Store results
        for t in range(TIMESTEPS_PER_DAY):
            results.append({
                'datetime': day_data.iloc[t]['datetime'],
                'date': date,
                'timestep': t,
                'price': prices[t],
                'power_kw': power_schedule[t],
                'soc': soc_schedule[t],
                'energy_kwh': soc_schedule[t] * CAPACITY,
                'action': 'charge' if power_schedule[t] > 0.1 else ('discharge' if power_schedule[t] < -0.1 else 'idle')
            })
        
        # Store daily summary
        if i == 0 or (i + 1) % 100 == 0:
            avg_price = np.mean(prices)
            print(f"  Day {date}: Revenue = €{revenue:.2f}, Avg Price = €{avg_price:.2f}/MWh")
    
    # Create results dataframe
    results_df = pd.DataFrame(results)
    
    # Calculate daily summaries
    daily_summary = results_df.groupby('date').agg({
        'price': ['mean', 'min', 'max', 'std'],
        'power_kw': lambda x: (x * DT).sum(),  # Total energy charged (kWh)
    }).reset_index()
    
    daily_summary.columns = ['date', 'avg_price', 'min_price', 'max_price', 'std_price', 'net_energy_kwh']
    
    # Calculate revenue for each day
    daily_revenues = []
    for date in results_df['date'].unique():
        day_data = results_df[results_df['date'] == date]
        # Revenue = sum(price * power * DT) where power is negative for discharge
        revenue = -(day_data['price'] * day_data['power_kw'] * DT).sum() / 1000  # Convert to €/MWh
        daily_revenues.append({'date': date, 'revenue': revenue})
    
    daily_revenue_df = pd.DataFrame(daily_revenues)
    daily_summary = daily_summary.merge(daily_revenue_df, on='date')
    
    return results_df, daily_summary


# Main execution
if __name__ == "__main__":
    # Process the data
    results_df, daily_summary = process_data('/mnt/user-data/uploads/data.csv')
    
    # Display summary statistics
    print("\n" + "="*80)
    print("OPTIMIZATION COMPLETE")
    print("="*80)
    print(f"\nTotal days processed: {len(daily_summary)}")
    print(f"Total timesteps: {len(results_df)}")
    print(f"\nTotal revenue: €{daily_summary['revenue'].sum():.2f}")
    print(f"Average daily revenue: €{daily_summary['revenue'].mean():.2f}")
    print(f"Best day revenue: €{daily_summary['revenue'].max():.2f}")
    print(f"Worst day revenue: €{daily_summary['revenue'].min():.2f}")
    
    # Save results
    print("\nSaving results...")
    results_df.to_csv('/mnt/user-data/outputs/battery_schedule_detailed.csv', index=False)
    daily_summary.to_csv('/mnt/user-data/outputs/battery_schedule_daily_summary.csv', index=False)
    
    print("\nFiles saved:")
    print("  - battery_schedule_detailed.csv: 15-minute schedule for all days")
    print("  - battery_schedule_daily_summary.csv: Daily revenue and statistics")
    
    # Display sample of results
    print("\n" + "="*80)
    print("SAMPLE SCHEDULE (First Day)")
    print("="*80)
    first_day = results_df['date'].iloc[0]
    sample = results_df[results_df['date'] == first_day].head(20)
    print(sample[['datetime', 'price', 'power_kw', 'soc', 'action']].to_string(index=False))
    
    print("\n" + "="*80)
    print("TOP 10 REVENUE DAYS")
    print("="*80)
    top_days = daily_summary.nlargest(10, 'revenue')
    print(top_days[['date', 'revenue', 'avg_price', 'min_price', 'max_price']].to_string(index=False))
