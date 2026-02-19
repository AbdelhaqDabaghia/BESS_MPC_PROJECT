#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: download_4years_energy_charts_ROBUST.py
# DESCRIPTION: Robust downloader with rate-limiting and error handling
# ═══════════════════════════════════════════════════════════════════════════════

import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
import os
import time

print("\n" + "="*80)
print("📥 DOWNLOADING 4 YEARS OF REAL DATA (ROBUST VERSION)")
print("="*80 + "\n")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

BASE_URL = "https://api.energy-charts.info"
ZONE = "DE-LU"  # Germany/Luxembourg
START_DATE = datetime(2022, 1, 1)
END_DATE = datetime(2025, 12, 31)
OUTPUT_FILE = "data/prices_4years.csv"
DELAY_BETWEEN_REQUESTS = 1.0  # Seconds (to avoid rate-limiting)
RETRY_ATTEMPTS = 3

print(f"[CONFIG]")
print(f"   API: Energy-Charts (Fraunhofer ISE)")
print(f"   Zone: {ZONE}")
print(f"   Period: {START_DATE.date()} to {END_DATE.date()}")
print(f"   Delay between requests: {DELAY_BETWEEN_REQUESTS}s")
print(f"   Output: {OUTPUT_FILE}\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Download data in monthly chunks with retry logic
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 1] Downloading data in monthly chunks...\n")

all_data = []

current_date = START_DATE
month_count = 0
total_months = (END_DATE.year - START_DATE.year) * 12 + (END_DATE.month - START_DATE.month) + 1

while current_date <= END_DATE:
    # End of month
    if current_date.month == 12:
        next_month = current_date.replace(year=current_date.year + 1, month=1, day=1)
    else:
        next_month = current_date.replace(month=current_date.month + 1, day=1)
    
    end_month = min(next_month - timedelta(days=1), END_DATE)
    
    month_count += 1
    progress = int(month_count / total_months * 100)
    
    print(f"   [{progress:3d}%] {current_date.date()} to {end_month.date()}", end=" ... ", flush=True)
    
    # Retry logic
    success = False
    for attempt in range(RETRY_ATTEMPTS):
        try:
            # Build API request
            start_str = current_date.strftime('%Y-%m-%d')
            end_str = end_month.strftime('%Y-%m-%d')
            
            url = f"{BASE_URL}/price"
            params = {
                'bzn': ZONE,
                'start': start_str,
                'end': end_str,
            }
            
            # Make request with timeout
            response = requests.get(url, params=params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                
                # Extract timestamps and prices
                timestamps = data.get('unix_seconds', [])
                prices = data.get('price', [])
                
                if timestamps and prices:
                    # Add to data
                    for ts, price in zip(timestamps, prices):
                        if ts is not None and price is not None:
                            all_data.append({
                                'timestamp': datetime.fromtimestamp(ts),
                                'price': price
                            })
                    
                    print(f"✅ {len(prices)} prices")
                    success = True
                    break
                else:
                    print(f"⚠️  No data")
                    success = True
                    break
            
            elif response.status_code == 429:  # Too Many Requests
                if attempt < RETRY_ATTEMPTS - 1:
                    print(f"⏱️  Rate-limited (attempt {attempt+1}/{RETRY_ATTEMPTS})", end="")
                    time.sleep(5)  # Wait 5 seconds before retry
                    print(", retrying...", end=" ")
                else:
                    print(f"❌ Rate-limited after {RETRY_ATTEMPTS} attempts")
                    success = True
                    break
            
            else:
                print(f"❌ HTTP {response.status_code}")
                success = True
                break
        
        except requests.Timeout:
            if attempt < RETRY_ATTEMPTS - 1:
                print(f"⏱️  Timeout (attempt {attempt+1}/{RETRY_ATTEMPTS})", end="")
                time.sleep(3)
                print(", retrying...", end=" ")
            else:
                print(f"❌ Timeout after {RETRY_ATTEMPTS} attempts")
                success = True
                break
        
        except Exception as e:
            print(f"❌ Error: {str(e)[:30]}")
            success = True
            break
    
    if not success:
        print("Failed to download this month, skipping")
    
    # Delay between requests to avoid rate-limiting
    time.sleep(DELAY_BETWEEN_REQUESTS)
    
    # Move to next month
    current_date = next_month

print(f"\n   ✅ Total: {len(all_data)} data points\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Convert to DataFrame and handle duplicates
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 2] Converting to DataFrame and handling duplicates...\n")

df = pd.DataFrame(all_data)

# Sort by timestamp
df = df.sort_values('timestamp').reset_index(drop=True)

print(f"   Initial rows: {len(df)}")

# Remove EXACT duplicates (same timestamp AND same price)
df = df.drop_duplicates(subset=['timestamp', 'price'], keep='first')

print(f"   After removing exact duplicates: {len(df)}")

# Remove duplicate timestamps (keep first occurrence)
df = df.drop_duplicates(subset=['timestamp'], keep='first')

print(f"   After removing duplicate timestamps: {len(df)}")

print(f"\n   ✅ Final DataFrame: {len(df)} rows")
print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"   Price stats:")
print(f"      Mean: {df['price'].mean():.2f} EUR/MWh")
print(f"      Std:  {df['price'].std():.2f} EUR/MWh")
print(f"      Min:  {df['price'].min():.2f} EUR/MWh")
print(f"      Max:  {df['price'].max():.2f} EUR/MWh\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Resample to 15-minute intervals (if hourly)
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 3] Checking frequency and resampling...\n")

if len(df) > 1:
    time_diff = df['timestamp'].iloc[1] - df['timestamp'].iloc[0]
    print(f"   Current interval: {time_diff}")
    
    if time_diff == timedelta(hours=1):
        print("   Data is HOURLY - converting to 15-min intervals\n")
        
        try:
            # Set timestamp as index WITHOUT duplicates
            df = df.set_index('timestamp')
            
            # Resample to 15-min with linear interpolation
            df = df.resample('15min').interpolate(method='linear')
            
            # Reset index
            df = df.reset_index()
            
            print(f"   ✅ Converted to 15-min: {len(df)} rows\n")
        
        except ValueError as e:
            print(f"   ❌ Error resampling: {e}")
            print(f"   Using hourly data instead\n")
            df = df.reset_index()
    
    elif time_diff == timedelta(minutes=15):
        print("   ✅ Already 15-min data\n")
    
    else:
        print(f"   ⚠️  Unexpected frequency: {time_diff}")
        print("   Keeping original frequency\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Remove negative/extreme prices (data quality)
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 4] Data quality check...\n")

print(f"   Before filtering: {len(df)} rows")

# Remove extremely negative prices (data errors)
# Real ENTSO-E can have negative prices, but -500 is suspicious
df = df[(df['price'] >= -100) & (df['price'] <= 1000)]

print(f"   After removing extreme values: {len(df)} rows")
print(f"   New price range: {df['price'].min():.2f} - {df['price'].max():.2f} EUR/MWh\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Save to CSV
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 5] Saving to CSV...\n")

os.makedirs('data', exist_ok=True)

# Keep only necessary columns and drop any remaining NaN
df_final = df[['timestamp', 'price']].copy()
df_final = df_final.dropna()

df_final.to_csv(OUTPUT_FILE, index=False)

print(f"   ✅ Saved to: {OUTPUT_FILE}")
print(f"   Total samples: {len(df_final)}\n")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: Verify
# ─────────────────────────────────────────────────────────────────────────────

print("[STEP 6] Verifying...\n")

df_verify = pd.read_csv(OUTPUT_FILE)

years = len(df_verify) / (24 * 365) if len(df_verify) > 0 else 0
if 'timestamp' in df_verify.columns:
    df_verify['timestamp'] = pd.to_datetime(df_verify['timestamp'])

print(f"   ✅ File verified: {len(df_verify)} rows")
print(f"   ✅ Data length: {years:.2f} years")
if len(df_verify) > 0:
    print(f"   ✅ Date range: {df_verify['timestamp'].min()} to {df_verify['timestamp'].max()}\n")

# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

print("="*80)
print("✅ REAL DATA READY!")
print("="*80)

if len(df_verify) > 0:
    print(f"""
📊 DATASET SUMMARY:
   File: {OUTPUT_FILE}
   Samples: {len(df_verify)} ({years:.2f} years of data)
   
📈 PRICE STATISTICS:
   Mean: {df_verify['price'].mean():.2f} EUR/MWh
   Std:  {df_verify['price'].std():.2f} EUR/MWh
   Min:  {df_verify['price'].min():.2f} EUR/MWh
   Max:  {df_verify['price'].max():.2f} EUR/MWh
   
✅ REAL ENTSO-E DATA FROM ENERGY-CHARTS API!

🚀 NEXT STEPS:
   1. Run: python train_forecaster.py
   2. Wait 15-20 minutes for training
   3. Run: python test_model_4years.py
   4. Run: python app.py
""")
else:
    print("\n⚠️  WARNING: No data downloaded!")
    print("   The API may be rate-limited or unavailable.")
    print("   Try downloading manually from: https://transparency.entsoe.eu/")

print("="*80 + "\n")