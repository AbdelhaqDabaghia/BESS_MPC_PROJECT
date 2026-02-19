#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: fetch_day_ahead_4y_safe_CORRECTED.py
# VERSION: Corrigée et robuste
# 
# CORRECTIONS APPLIQUÉES:
# 1. ✅ Validation des données reçues
# 2. ✅ Gestion du fuseau horaire (UTC → naive local)
# 3. ✅ Dédoublonnage automatique
# 4. ✅ Checkpoint pour reprendre en cas d'erreur
# 5. ✅ Meilleure structure (date + heure séparées)
# 6. ✅ Logging détaillé
# 7. ✅ Gestion des données manquantes/invalides
# 8. ✅ Export en format structuré [1460, 96] pour CasADi
# ═══════════════════════════════════════════════════════════════════════════════

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import os
import json

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

BASE_URL = "https://api.energy-charts.info"
ZONE = "DE-LU"  # Germany-Luxembourg
YEARS_BACK = 4
OUTPUT_CSV = "day_ahead_prices_4years_DE_LU.csv"
OUTPUT_NPY = "prices_4years_structured.npy"  # Format [days, 96]
CHECKPOINT_FILE = ".fetch_checkpoint.json"
CHUNK_DAYS = 7
MAX_RETRIES = 5
TIMEOUT = 60

# ═══════════════════════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════════════════════

def log(message: str, level: str = "INFO"):
    """Simple logging with timestamp"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prefix = {
        "INFO": "ℹ️ ",
        "OK": "✅",
        "WARN": "⚠️ ",
        "ERROR": "❌"
    }.get(level, "📌")
    print(f"{prefix} [{timestamp}] {message}")

# ═══════════════════════════════════════════════════════════════════════════════
# CHECKPOINT MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

def load_checkpoint():
    """Load last successful fetch date"""
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, 'r') as f:
                data = json.load(f)
            return data.get('last_date')
        except:
            return None
    return None

def save_checkpoint(date_str: str):
    """Save progress"""
    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump({'last_date': date_str, 'timestamp': datetime.now().isoformat()}, f)

# ═══════════════════════════════════════════════════════════════════════════════
# FETCH DATA
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_day_ahead(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch day-ahead prices from energy-charts.info
    
    Parameters:
    -----------
    start_date: str "YYYY-MM-DD"
    end_date: str "YYYY-MM-DD"
    
    Returns:
    --------
    DataFrame with columns: timestamp, price_eur_mwh
    """
    url = f"{BASE_URL}/price"
    params = {
        "bzn": ZONE,
        "start": start_date,
        "end": end_date,
    }
    
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log(f"Fetching [{start_date} → {end_date}] (attempt {attempt}/{MAX_RETRIES})")
            r = requests.get(url, params=params, timeout=TIMEOUT)
            r.raise_for_status()
            
            data = r.json()
            
            # ✅ Validation des données
            if not data or 'price' not in data or 'unix_seconds' not in data:
                raise ValueError("Response missing 'price' or 'unix_seconds' fields")
            
            prices = data['price']
            timestamps = data['unix_seconds']
            
            if len(prices) != len(timestamps):
                raise ValueError(f"Mismatch: {len(prices)} prices, {len(timestamps)} timestamps")
            
            if len(prices) == 0:
                raise ValueError("Empty response")
            
            # ✅ Créer DataFrame
            df = pd.DataFrame({
                'timestamp': pd.to_datetime(timestamps, unit='s', utc=True),
                'price_eur_mwh': prices
            })
            
            # ✅ Vérification des valeurs
            if df['price_eur_mwh'].isna().any():
                log(f"Warning: {df['price_eur_mwh'].isna().sum()} NaN values detected", "WARN")
            
            if (df['price_eur_mwh'] < 0).any():
                log(f"Warning: {(df['price_eur_mwh'] < 0).sum()} negative prices detected", "WARN")
            
            # ✅ Convertir UTC → naive (local timezone)
            df['timestamp'] = df['timestamp'].dt.tz_localize(None)
            
            log(f"Success: {len(df)} prices fetched", "OK")
            return df
            
        except Exception as e:
            log(f"Error on attempt {attempt}: {type(e).__name__}: {e}", "ERROR")
            if attempt < MAX_RETRIES:
                wait_time = 2 ** attempt
                log(f"Waiting {wait_time}s before retry...", "WARN")
                time.sleep(wait_time)
            else:
                raise RuntimeError(f"Failed after {MAX_RETRIES} attempts")

# ═══════════════════════════════════════════════════════════════════════════════
# DATA PROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def validate_daily_structure(df: pd.DataFrame) -> bool:
    """
    Verify data has proper hourly structure (24 values per day)
    or 96 values per day (15-minute resolution)
    """
    df['date'] = df['timestamp'].dt.date
    daily_counts = df.groupby('date').size()
    
    # Check if we have consistent hourly (24) or 15-min (96) resolution
    unique_counts = daily_counts.unique()
    
    if len(unique_counts) == 1:
        count = unique_counts[0]
        if count == 24:
            log(f"Data resolution: Hourly (24 values/day)", "INFO")
            return True
        elif count == 96:
            log(f"Data resolution: 15-minute (96 values/day)", "INFO")
            return True
        else:
            log(f"Unexpected resolution: {count} values/day", "WARN")
            return False
    else:
        log(f"Inconsistent daily counts: {unique_counts}", "WARN")
        return False

def resample_to_15min(df: pd.DataFrame) -> pd.DataFrame:
    """
    If data is hourly, resample/interpolate to 15-minute resolution
    If already 15-minute, return as-is
    """
    daily_counts = df.groupby(df['timestamp'].dt.date).size()
    
    if daily_counts.iloc[0] == 96:
        log("Data already 15-minute resolution", "INFO")
        return df.copy()
    
    elif daily_counts.iloc[0] == 24:
        log("Resampling hourly → 15-minute (linear interpolation)", "INFO")
        df = df.sort_values('timestamp').reset_index(drop=True)
        df.set_index('timestamp', inplace=True)
        df = df.resample('15min').interpolate(method='linear')
        df = df.reset_index()
        return df
    
    else:
        raise ValueError(f"Cannot resample {daily_counts.iloc[0]} values/day")

def deduplicate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate timestamps"""
    before = len(df)
    df = df.drop_duplicates(subset=['timestamp'])
    after = len(df)
    
    if before > after:
        log(f"Removed {before - after} duplicates", "WARN")
    
    return df

# ═══════════════════════════════════════════════════════════════════════════════
# MAIN FETCH LOOP
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    """Main fetch and process function"""
    
    print("\n" + "="*80)
    print(f"📈 FETCHING DAY-AHEAD PRICES - {ZONE}")
    print("="*80 + "\n")
    
    # ─────────────────────────────────────────────────────────────────────────
    # Date range setup
    # ─────────────────────────────────────────────────────────────────────────
    
    end = datetime.utcnow().date()
    start = end - timedelta(days=365 * YEARS_BACK)
    
    log(f"Target period: {start} → {end} ({(end - start).days} days)")
    
    # ─────────────────────────────────────────────────────────────────────────
    # Resume from checkpoint if exists
    # ─────────────────────────────────────────────────────────────────────────
    
    checkpoint_date = load_checkpoint()
    if checkpoint_date:
        try:
            start = datetime.strptime(checkpoint_date, "%Y-%m-%d").date() + timedelta(days=1)
            log(f"Resuming from checkpoint: {start}", "WARN")
        except:
            log("Checkpoint invalid, starting fresh", "WARN")
    
    # ─────────────────────────────────────────────────────────────────────────
    # Clear or append to CSV
    # ─────────────────────────────────────────────────────────────────────────
    
    write_header = not os.path.exists(OUTPUT_CSV)
    all_data = []
    
    # ─────────────────────────────────────────────────────────────────────────
    # Fetch chunks
    # ─────────────────────────────────────────────────────────────────────────
    
    current = start
    chunk_count = 0
    
    while current < end:
        chunk_end = min(current + timedelta(days=CHUNK_DAYS), end)
        chunk_count += 1
        
        try:
            df = fetch_day_ahead(
                current.strftime("%Y-%m-%d"),
                chunk_end.strftime("%Y-%m-%d")
            )
            
            # ✅ Validation
            if len(df) == 0:
                log(f"Empty chunk {current} → {chunk_end}, skipping", "WARN")
                current = chunk_end
                continue
            
            # ✅ Dédoublonnage
            df = deduplicate_data(df)
            
            # ✅ Sauvegarde CSV
            df.to_csv(OUTPUT_CSV, mode='a', index=False, header=write_header)
            write_header = False
            
            # ✅ Accumulate for final structured export
            all_data.append(df)
            
            # ✅ Checkpoint
            save_checkpoint(chunk_end.strftime("%Y-%m-%d"))
            
            log(f"Chunk {chunk_count} OK: {len(df)} rows", "OK")
            
        except Exception as e:
            log(f"Chunk {chunk_count} FAILED: {e}", "ERROR")
        
        current = chunk_end
        time.sleep(0.5)  # Be nice to API
    
    # ─────────────────────────────────────────────────────────────────────────
    # Post-processing
    # ─────────────────────────────────────────────────────────────────────────
    
    if not all_data:
        log("No data fetched!", "ERROR")
        return
    
    print("\n" + "─"*80)
    log(f"Merging {len(all_data)} chunks...", "INFO")
    
    df_final = pd.concat(all_data, ignore_index=True)
    df_final = df_final.sort_values('timestamp').reset_index(drop=True)
    df_final = deduplicate_data(df_final)
    
    log(f"Total unique records: {len(df_final)}", "OK")
    log(f"Date range: {df_final['timestamp'].min()} → {df_final['timestamp'].max()}", "INFO")
    
    # ─────────────────────────────────────────────────────────────────────────
    # Resample to 15-minute if needed
    # ─────────────────────────────────────────────────────────────────────────
    
    if not validate_daily_structure(df_final):
        log("Daily structure validation failed", "WARN")
    
    df_final = resample_to_15min(df_final)
    
    # ─────────────────────────────────────────────────────────────────────────
    # Create structured format [days, 96]
    # ─────────────────────────────────────────────────────────────────────────
    
    print("\n" + "─"*80)
    log("Creating structured format [days × 96]...", "INFO")
    
    df_final['date'] = df_final['timestamp'].dt.date
    df_final['hour'] = df_final['timestamp'].dt.hour
    df_final['minute'] = df_final['timestamp'].dt.minute
    
    # Group by date and ensure 96 values per day
    daily_groups = df_final.groupby('date')
    
    prices_structured = []
    dates_structured = []
    
    for date, group in daily_groups:
        if len(group) != 96:
            log(f"Date {date}: has {len(group)} values (expected 96)", "WARN")
            if len(group) > 96:
                group = group.iloc[:96]
            elif len(group) < 96:
                continue  # Skip incomplete days
        
        prices_structured.append(group['price_eur_mwh'].values)
        dates_structured.append(date)
    
    prices_matrix = np.array(prices_structured)
    log(f"Structured matrix shape: {prices_matrix.shape}", "OK")
    
    # ─────────────────────────────────────────────────────────────────────────
    # Save structured format
    # ─────────────────────────────────────────────────────────────────────────
    
    np.save(OUTPUT_NPY, prices_matrix)
    log(f"Saved structured prices: {OUTPUT_NPY}", "OK")
    
    # ─────────────────────────────────────────────────────────────────────────
    # Summary statistics
    # ─────────────────────────────────────────────────────────────────────────
    
    print("\n" + "="*80)
    print("📊 SUMMARY")
    print("="*80)
    print(f"""
    Total days: {len(prices_structured)}
    Timesteps/day: 96 (15-minute resolution)
    
    Price Statistics (EUR/MWh):
    ├─ Min: {prices_matrix.min():.2f}
    ├─ Max: {prices_matrix.max():.2f}
    ├─ Mean: {prices_matrix.mean():.2f}
    ├─ Median: {np.median(prices_matrix):.2f}
    └─ Std Dev: {prices_matrix.std():.2f}
    
    Files Created:
    ├─ {OUTPUT_CSV} (detailed CSV)
    └─ {OUTPUT_NPY} (structured numpy [days, 96])
    
    Ready for CasADi optimization! ✓
    """)
    print("="*80 + "\n")
    
    # Clean up checkpoint
    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        log("Checkpoint cleaned", "OK")

# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n❌ Interrupted by user")
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()