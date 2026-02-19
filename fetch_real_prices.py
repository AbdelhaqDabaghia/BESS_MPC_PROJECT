
from common.data_sources import PriceDataLoader
import pandas as pd
from datetime import datetime, timedelta

def download_datasets(zone='DE_LU', days=7):
    loader = PriceDataLoader()
    ec = loader.energy_charts
    
    end_date = datetime.now()
    start_date = (end_date - timedelta(days=days)).strftime('%Y-%m-%d')
    end_date_str = end_date.strftime('%Y-%m-%d')
    
    print(f"Fetching data for {zone} for the last {days} days...")
    
    # 1. Prices
    result = loader.load_all_prices(zone, n_days=days)
    df_da = result['day_ahead']
    df_id = result['intraday']
    
    if isinstance(df_id, dict):
        df_id = pd.DataFrame({'timestamp': df_da['timestamp'], 'price_id': df_id['mid']})
    else:
        df_id = df_id.rename(columns={'price': 'price_id'})

    # 2. Features
    print("Fetching Load...")
    df_load = ec.get_load(zone, start_date, end_date_str)
    
    print("Fetching Renewables...")
    df_ren = ec.get_renewables_forecast(zone, start_date, end_date_str)
    
    # 3. Merge
    print("\nMerging datasets...")
    df_final = df_da.rename(columns={'price': 'price_da'})
    
    def force_naive_ns(df):
        if len(df) == 0: return df
        # Convert to datetime, force UTC, then strip TZ
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True).dt.tz_localize(None)
        # Ensure exact precision [ns] for merge_asof
        df['timestamp'] = df['timestamp'].astype('datetime64[ns]')
        return df

    df_final = force_naive_ns(df_final)
    df_id = force_naive_ns(df_id)
    df_load = force_naive_ns(df_load)
    df_ren = force_naive_ns(df_ren)
    
    # Fill missing features with dummy if empty (to avoid merge skip)
    if len(df_load) == 0:
        print("[Warning] Using Dummy Load")
        df_load = pd.DataFrame({'timestamp': df_final['timestamp'], 'load_forecast': 50000.0})
    if len(df_ren) == 0:
        print("[Warning] Using Dummy Renewables")
        df_ren = pd.DataFrame({
            'timestamp': df_final['timestamp'], 
            'wind_onshore_forecast': 10000.0,
            'wind_offshore_forecast': 5000.0,
            'solar_forecast': 0.0
        })

    for name, df in [('ID', df_id), ('Load', df_load), ('Ren', df_ren)]:
        print(f"Merging {name} ({len(df)} pts)...")
        df_final = pd.merge_asof(
            df_final.sort_values('timestamp'),
            df.sort_values('timestamp'),
            on='timestamp',
            direction='backward'
        )
    
    # Fill any NaNs from merge
    df_final = df_final.ffill().bfill()
    
    df_final.to_csv("simulation_data_real.csv", index=False)
    print(f"✅ Success! Saved {len(df_final)} rows to simulation_data_real.csv")
    print(df_final.head(2))

if __name__ == "__main__":
    download_datasets(days=14)
