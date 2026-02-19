
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from common.data_sources import EnergyChartsClient, PriceDataLoader
import os

def fetch_chunk(client, zone, start_date, end_date):
    """Fetch a single month chunk of data."""
    start_str = start_date.strftime('%Y-%m-%d')
    end_str = end_date.strftime('%Y-%m-%d')
    
    print(f"  Fetching: {start_str} to {end_str}")
    
    results = {}
    try:
        # 1. Day-Ahead Prices
        results['da'] = client.get_day_ahead_prices(zone, start_str, end_str)
        # 2. Intraday Prices
        results['id'] = client.get_intraday_prices(zone, start_str, end_str)
        # 3. Load
        results['load'] = client.get_load(zone, start_str, end_str)
        # 4. Renewables
        results['ren'] = client.get_renewables_forecast(zone, start_str, end_str)
    except Exception as e:
        print(f"  Error in chunk {start_str}: {e}")
        
    return results

def download_4_years(zone='DE_LU', output_file="simulation_data_4y.csv"):
    ec = EnergyChartsClient()
    
    end_date = datetime.now()
    # 4 years = ~1460 days
    start_date = end_date - timedelta(days=4*365)
    
    print(f"Starting 4-Year Fetch for {zone}...")
    print(f"Period: {start_date.date()} to {end_date.date()}")
    
    all_da, all_id, all_load, all_ren = [], [], [], []
    
    curr = start_date
    while curr < end_date:
        chunk_end = min(curr + timedelta(days=30), end_date)
        chunk_data = fetch_chunk(ec, zone, curr, chunk_end)
        
        if 'da' in chunk_data and not chunk_data['da'].empty: all_da.append(chunk_data['da'])
        if 'id' in chunk_data and not chunk_data['id'].empty: all_id.append(chunk_data['id'])
        if 'load' in chunk_data and not chunk_data['load'].empty: all_load.append(chunk_data['load'])
        if 'ren' in chunk_data and not chunk_data['ren'].empty: all_ren.append(chunk_data['ren'])
        
        curr = chunk_end + timedelta(days=1)

    # 1. Concatenate
    print("\nProcessing Dataframes...")
    df_da = pd.concat(all_da).drop_duplicates('timestamp') if all_da else pd.DataFrame()
    df_id = pd.concat(all_id).drop_duplicates('timestamp') if all_id else pd.DataFrame()
    df_load = pd.concat(all_load).drop_duplicates('timestamp') if all_load else pd.DataFrame()
    df_ren = pd.concat(all_ren).drop_duplicates('timestamp') if all_ren else pd.DataFrame()

    if df_da.empty:
        print("Error: No Day-Ahead data found.")
        return

    # 2. Resample and Interpolate to 15-min
    def process_df(df, col_name, interp=True):
        if df.empty: return pd.DataFrame(columns=['timestamp', col_name])
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True).dt.tz_localize(None)
        df = df.set_index('timestamp').resample('15min').asfreq()
        if interp:
            df[col_name] = df[df.columns[0]].interpolate(method='linear')
        else:
            df[col_name] = df[df.columns[0]].ffill()
        return df.reset_index()

    print("Interpolating and Merging...")
    df_da_15 = process_df(df_da, 'price_da', interp=True) # DA is hourly, interpolate for smooth profile
    df_id_15 = process_df(df_id, 'price_id', interp=True) # Intraday is hourly, interpolate for V/A
    df_load_15 = process_df(df_load, 'load_forecast', interp=True)
    df_ren_15 = process_df(df_ren, 'ren', interp=True) # This handles multiple ren cols differently

    # Handle multi-col for renewables
    if not df_ren.empty:
        df_ren['timestamp'] = pd.to_datetime(df_ren['timestamp'], utc=True).dt.tz_localize(None)
        df_ren = df_ren.set_index('timestamp').resample('15min').interpolate(method='linear').reset_index()
    
    # 3. Final Merge
    final_df = df_da_15
    for other in [df_id_15, df_load_15, df_ren]:
        if not other.empty:
            final_df = pd.merge(final_df, other, on='timestamp', how='left')
    
    # Fill remaining NaNs
    final_df = final_df.ffill().bfill()
    
    # Save
    final_df.to_csv(output_file, index=False)
    print(f"✅ Success! Saved {len(final_df)} rows to {output_file}")
    print(final_df.head())

if __name__ == "__main__":
    download_4_years(output_file="simulation_data_4y.csv")
