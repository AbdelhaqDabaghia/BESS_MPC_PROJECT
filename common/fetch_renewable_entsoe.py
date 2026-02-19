"""
=============================================================================
 fetch_renewable_entsoe.py
 
 Récupère les données éoliennes et solaires depuis ENTSO-E:
   - Génération réelle (actual) wind + solar
   - Prévisions DA (day-ahead forecasts) wind + solar
   - Prévisions ID (intraday forecasts) wind + solar
 
 Ces données expliquent ~80% de la volatilité intraday en DE-LU.
 
 Usage:
   python fetch_renewable_entsoe.py --token YOUR_TOKEN \
     --zone DE_LU --start 2022-01-01 --end 2025-07-31
=============================================================================
"""

import argparse
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import xml.etree.ElementTree as ET
import os
import sys

ENTSOE_BASE = "https://web-api.tp.entsoe.eu/api"

# Codes ENTSO-E
ZONE_CODES = {
    'DE_LU': '10Y1001A1001A82H',
    'DE':    '10Y1001A1001A83F',
    'FR':    '10YFR-RTE------C',
}

# B16 = Solar, B18 = Wind Offshore, B19 = Wind Onshore
PSR_TYPES = {
    'solar':         'B16',
    'wind_offshore': 'B18',
    'wind_onshore':  'B19',
}


def fetch_entsoe_generation(token, zone, start, end, psr_type, process_type='A16'):
    """
    Fetch generation data from ENTSO-E.
    
    process_type:
      A16 = Actual generation (realised)
      A01 = Day-ahead forecast
      A40 = Intraday forecast (total load, not per type)
    
    Document type:
      A75 = Actual generation per type
      A69 = Wind/solar generation forecasts (DA)
      A74 = Wind/solar generation forecasts (intraday)
    """
    
    if process_type == 'A16':
        doc_type = 'A75'  # Actual generation per type
    elif process_type == 'A01':
        doc_type = 'A69'  # Wind/solar forecast DA
    elif process_type == 'A40':
        doc_type = 'A74'  # Wind/solar forecast intraday
    else:
        doc_type = 'A75'
    
    area_code = ZONE_CODES.get(zone, zone)
    all_records = []
    
    # ENTSO-E limite à ~1 an par requête
    current = start
    while current < end:
        chunk_end = min(current + timedelta(days=365), end)
        
        params = {
            'securityToken': token,
            'documentType': doc_type,
            'processType': process_type,
            'in_Domain': area_code,
            'periodStart': current.strftime('%Y%m%d0000'),
            'periodEnd': chunk_end.strftime('%Y%m%d0000'),
        }
        
        # Pour actual generation, on a besoin de PsrType
        if doc_type == 'A75':
            params['PsrType'] = psr_type
        elif doc_type in ('A69', 'A74'):
            params['PsrType'] = psr_type
        
        retry = 0
        while retry < 3:
            try:
                resp = requests.get(ENTSOE_BASE, params=params, timeout=120)
                if resp.status_code == 200:
                    break
                elif resp.status_code == 429:
                    print(f"    Rate limited, waiting 60s...")
                    time.sleep(60)
                    retry += 1
                elif resp.status_code == 400:
                    # No data for this period
                    print(f"    No data {current.date()} → {chunk_end.date()} (400)")
                    break
                else:
                    print(f"    HTTP {resp.status_code} for {current.date()}")
                    retry += 1
                    time.sleep(5)
            except Exception as e:
                print(f"    Error: {e}")
                retry += 1
                time.sleep(10)
        
        if resp.status_code == 200:
            records = parse_entsoe_xml(resp.text)
            all_records.extend(records)
            print(f"    {current.date()} → {chunk_end.date()}: {len(records):,} points")
        
        current = chunk_end
        time.sleep(1)  # Rate limiting
    
    return all_records


def parse_entsoe_xml(xml_text):
    """Parse ENTSO-E XML response into list of (timestamp, value) tuples."""
    records = []
    
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return records
    
    ns = {'ns': 'urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0'}
    
    # Try multiple namespace patterns
    timeseries = root.findall('.//ns:TimeSeries', ns)
    if not timeseries:
        # Try without namespace
        timeseries = root.findall('.//{urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0}TimeSeries')
    if not timeseries:
        # Try generic
        for child in root.iter():
            if 'TimeSeries' in child.tag:
                timeseries.append(child)
    
    for ts in timeseries:
        # Find Period elements
        periods = []
        for child in ts.iter():
            if 'Period' in child.tag:
                periods.append(child)
        
        for period in periods:
            # Get start time
            start_str = None
            resolution = None
            
            for child in period.iter():
                tag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
                if tag == 'start':
                    start_str = child.text
                elif tag == 'resolution':
                    resolution = child.text
            
            if not start_str:
                continue
            
            try:
                start_time = pd.to_datetime(start_str)
            except:
                continue
            
            # Determine step
            if resolution == 'PT15M':
                step = timedelta(minutes=15)
            elif resolution == 'PT60M' or resolution == 'PT1H':
                step = timedelta(hours=1)
            elif resolution == 'PT30M':
                step = timedelta(minutes=30)
            else:
                step = timedelta(minutes=15)
            
            # Get Points
            points = []
            for child in period.iter():
                tag = child.tag.split('}')[-1] if '}' in child.tag else child.tag
                if tag == 'Point':
                    pos = None
                    qty = None
                    for pc in child.iter():
                        ptag = pc.tag.split('}')[-1] if '}' in pc.tag else pc.tag
                        if ptag == 'position':
                            pos = int(pc.text)
                        elif ptag == 'quantity':
                            qty = float(pc.text)
                    if pos is not None and qty is not None:
                        points.append((pos, qty))
            
            for pos, qty in points:
                ts_time = start_time + step * (pos - 1)
                records.append((ts_time, qty))
    
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--token', required=True)
    parser.add_argument('--zone', default='DE_LU')
    parser.add_argument('--start', default='2022-01-01')
    parser.add_argument('--end', default='2025-07-31')
    parser.add_argument('--output_dir', default='.')
    args = parser.parse_args()
    
    start = datetime.strptime(args.start, '%Y-%m-%d')
    end = datetime.strptime(args.end, '%Y-%m-%d')
    
    print("=" * 60)
    print(f"  ENTSO-E Renewable Data Fetch")
    print(f"  Zone: {args.zone} | {start.date()} → {end.date()}")
    print("=" * 60)
    
    all_data = {}
    
    # ─── 1. ACTUAL GENERATION ───
    print("\n[1/3] Actual generation (A16)...")
    
    for name, psr in PSR_TYPES.items():
        print(f"\n  → {name} ({psr}):")
        records = fetch_entsoe_generation(args.token, args.zone, start, end, psr, 'A16')
        if records:
            df = pd.DataFrame(records, columns=['timestamp', f'{name}_actual'])
            df = df.sort_values('timestamp').drop_duplicates(subset='timestamp')
            all_data[f'{name}_actual'] = df
            print(f"    Total: {len(df):,} points")
            print(f"    Range: [{df[f'{name}_actual'].min():.0f}, {df[f'{name}_actual'].max():.0f}] MW")
    
    # ─── 2. DAY-AHEAD FORECASTS ───
    print("\n[2/3] Day-ahead forecasts (A01)...")
    
    for name, psr in PSR_TYPES.items():
        print(f"\n  → {name} forecast DA ({psr}):")
        records = fetch_entsoe_generation(args.token, args.zone, start, end, psr, 'A01')
        if records:
            df = pd.DataFrame(records, columns=['timestamp', f'{name}_forecast_da'])
            df = df.sort_values('timestamp').drop_duplicates(subset='timestamp')
            all_data[f'{name}_forecast_da'] = df
            print(f"    Total: {len(df):,} points")
    
    # ─── 3. INTRADAY FORECASTS ───
    print("\n[3/3] Intraday forecasts (A40)...")
    
    for name, psr in PSR_TYPES.items():
        print(f"\n  → {name} forecast ID ({psr}):")
        records = fetch_entsoe_generation(args.token, args.zone, start, end, psr, 'A40')
        if records:
            df = pd.DataFrame(records, columns=['timestamp', f'{name}_forecast_id'])
            df = df.sort_values('timestamp').drop_duplicates(subset='timestamp')
            all_data[f'{name}_forecast_id'] = df
            print(f"    Total: {len(df):,} points")
    
    # ─── MERGE ALL ───
    print("\n[MERGE] Combining all data...")
    
    if not all_data:
        print("  ⚠️ No data fetched!")
        return
    
    # Start with the first dataframe
    keys = list(all_data.keys())
    merged = all_data[keys[0]]
    
    for key in keys[1:]:
        merged = pd.merge(merged, all_data[key], on='timestamp', how='outer')
    
    merged = merged.sort_values('timestamp').reset_index(drop=True)
    
    # Compute derived features
    if 'wind_onshore_actual' in merged.columns and 'wind_offshore_actual' in merged.columns:
        merged['wind_total_actual'] = (merged['wind_onshore_actual'].fillna(0) + 
                                        merged['wind_offshore_actual'].fillna(0))
    
    if 'wind_onshore_forecast_da' in merged.columns and 'wind_offshore_forecast_da' in merged.columns:
        merged['wind_total_forecast_da'] = (merged['wind_onshore_forecast_da'].fillna(0) + 
                                             merged['wind_offshore_forecast_da'].fillna(0))
    
    # Forecast errors (actual - forecast = surprise)
    if 'solar_actual' in merged.columns and 'solar_forecast_da' in merged.columns:
        merged['solar_forecast_error'] = merged['solar_actual'] - merged['solar_forecast_da']
    
    if 'wind_total_actual' in merged.columns and 'wind_total_forecast_da' in merged.columns:
        merged['wind_forecast_error'] = merged['wind_total_actual'] - merged['wind_total_forecast_da']
    
    # Total renewable
    if 'wind_total_actual' in merged.columns and 'solar_actual' in merged.columns:
        merged['renewable_total'] = (merged['wind_total_actual'].fillna(0) + 
                                      merged['solar_actual'].fillna(0))
    
    # Save
    output_path = os.path.join(args.output_dir, 'renewable_data.csv')
    merged.to_csv(output_path, index=False)
    
    print(f"\n  ✅ Saved: {output_path}")
    print(f"  Total rows: {len(merged):,}")
    print(f"  Period: {merged['timestamp'].min()} → {merged['timestamp'].max()}")
    print(f"  Columns: {list(merged.columns)}")
    
    # Summary stats
    print(f"\n  ─── SUMMARY ───")
    for col in merged.columns:
        if col != 'timestamp':
            valid = merged[col].notna().sum()
            print(f"  {col:>30}: {valid:>8,} values | "
                  f"[{merged[col].min():>8.0f}, {merged[col].max():>8.0f}] MW")
    
    print(f"\n{'='*60}")


if __name__ == '__main__':
    main()