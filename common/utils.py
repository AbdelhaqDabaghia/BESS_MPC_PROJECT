# ═══════════════════════════════════════════════════════════
# FICHIER: common/utils.py (VERSION FINALE CORRIGÉE)
# ═══════════════════════════════════════════════════════════

import sys
import io

# ✅ FIX UTF-8: Forcer UTF-8 pour Windows
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import os
import numpy as np
import pandas as pd
import logging
from datetime import datetime
import json
import pickle
from pathlib import Path
import requests

from .config import BATTERY, LOGGING

# ========================================
# FETCH REAL PRICES
# ========================================
def fetch_real_prices_entso(country='LU'):
    """
    Fetch real day-ahead prices from the entsoe-api-latest.onrender.com 'prices_today' endpoint.
    Returns a 96‑value numpy array (15-minute resolution).
    Falls back to synthetic if request fails or data missing.
    """
    base_url = "https://entsoe-api-latest.onrender.com/prices/today"
    params = {"country": country.upper()}
    try:
        response = requests.get(base_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        # Expected: "data" field with price information
        if "data" in data:
            df = pd.DataFrame(data["data"])
            if 'Price (EUR/MWh)' in df.columns:
                prices = df['Price (EUR/MWh)'].astype(float).values
            else:
                raise ValueError("Price column not found")
        elif "prices" in data:
            prices = np.array(data["prices"], dtype=float)
        elif isinstance(data, list):
            prices = np.array(data, dtype=float)
        else:
            print("[WARNING] Unexpected API format, falling back to synthetic prices")
            raise ValueError("Bad format")

        # Convert to 96 15‑min values if needed
        if len(prices) == 24:  # hourly -> expand to 15‑min
            prices = np.repeat(prices, 4)

        return prices[:96]

    except Exception as e:
        print(f"[WARNING] Error calling price API: {e}")
        # fallback synthetic
        return 50 + 30 * np.sin(2 * np.pi * np.arange(96) / 96)

# ========================================
# LOGGING SETUP
# ========================================
def setup_logging(name):
    """Setup logger for a module"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.getLevelName(LOGGING['log_level']))
    
    # File handler
    log_file = Path(LOGGING['log_file'])
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    ))
    logger.addHandler(file_handler)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(
        '%(name)s - %(levelname)s - %(message)s'
    ))
    logger.addHandler(console_handler)
    
    return logger

logger = setup_logging(__name__)

# ========================================
# DATA MANAGEMENT
# ========================================

def load_data(filepath):
    """Load CSV data"""
    try:
        df = pd.read_csv(filepath, parse_dates=['timestamp'])
        logger.info(f"[OK] Loaded {len(df)} rows from {filepath}")
        return df
    except Exception as e:
        logger.error(f"[ERROR] Error loading data: {e}")
        raise

def save_results(results_dict, filename='results.pkl'):
    """Save simulation results"""
    results_path = Path(LOGGING['results_path']) / filename
    results_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(results_path, 'wb') as f:
        pickle.dump(results_dict, f)
    
    logger.info(f"[OK] Results saved to {results_path}")
    return results_path

def load_results(filename='results.pkl'):
    """Load simulation results"""
    results_path = Path(LOGGING['results_path']) / filename
    
    with open(results_path, 'rb') as f:
        results = pickle.load(f)
    
    logger.info(f"[OK] Results loaded from {results_path}")
    return results

# ========================================
# METRICS & ANALYSIS
# ========================================

class Metrics:
    """Calculate performance metrics"""
    
    @staticmethod
    def revenue_comparison(revenue_da, revenue_mpc):
        """Compare day-ahead vs MPC revenue"""
        gain_euro = revenue_mpc - revenue_da
        gain_pct = (gain_euro / abs(revenue_da) * 100) if revenue_da != 0 else 0
        
        return {
            'revenue_da': revenue_da,
            'revenue_mpc': revenue_mpc,
            'gain_euro': gain_euro,
            'gain_pct': gain_pct,
        }
    
    @staticmethod
    def soc_statistics(soc_array):
        """Calculate SoC statistics"""
        return {
            'mean': np.mean(soc_array),
            'std': np.std(soc_array),
            'min': np.min(soc_array),
            'max': np.max(soc_array),
            'range': np.max(soc_array) - np.min(soc_array),
        }
    
    @staticmethod
    def power_smoothness(power_array):
        """Calculate power smoothness (ramp rates)"""
        ramps = np.abs(np.diff(power_array))
        
        return {
            'mean_ramp': np.mean(ramps),
            'max_ramp': np.max(ramps),
            'std_ramp': np.std(ramps),
        }
    
    @staticmethod
    def cycle_equivalents(soc_array):
        """Calculate equivalent cycles from SoC"""
        dod = np.max(soc_array) - np.min(soc_array)
        cycles = np.sum(np.abs(np.diff(soc_array))) / 2
        
        return {
            'cycles_equivalent': cycles,
            'dod_max': dod,
        }
    
    @staticmethod
    def efficiency_analysis(power_in, power_out, capacity):
        """Analyze round-trip efficiency"""
        energy_in = np.sum(np.maximum(power_in, 0)) * 0.25 / 60
        energy_out = np.sum(np.maximum(-power_out, 0)) * 0.25 / 60
        
        efficiency = energy_out / energy_in if energy_in > 0 else 1.0
        
        return {
            'energy_in_kwh': energy_in,
            'energy_out_kwh': energy_out,
            'efficiency': efficiency,
        }

# ========================================
# SAFETY CHECKS
# ========================================

class SafetyManager:
    """Manage safety constraints"""
    
    @staticmethod
    def clip_soc(soc, min_soc=BATTERY['min_soc'], max_soc=BATTERY['max_soc']):
        return np.clip(soc, min_soc * BATTERY['capacity_kwh'], 
                           max_soc * BATTERY['capacity_kwh'])
    
    @staticmethod
    def clip_power(power, max_power=BATTERY['max_power_kw']):
        return np.clip(power, -max_power, max_power)
    
    @staticmethod
    def check_emergency_conditions(soc, voltage=400):
        min_emergency = 0.05 * BATTERY['capacity_kwh']
        max_emergency = 1.0 * BATTERY['capacity_kwh']
        
        if soc < min_emergency or soc > max_emergency:
            return True, "SoC emergency"
        if voltage < 350 or voltage > 450:
            return True, "Voltage out of range"
        return False, "OK"

# ========================================
# DATA GENERATION (for testing)
# ========================================

def generate_sample_data(days=7, seed=42):
    """Generate synthetic sample data for testing"""
    np.random.seed(seed)
    timesteps = days * 96
    timestamps = pd.date_range('2025-12-18', periods=timesteps, freq='15min')
    hour_of_day = timestamps.hour + timestamps.minute / 60
    
    pv_actual = 50 * np.maximum(np.sin((hour_of_day - 6) * np.pi / 12), 0)
    pv_actual += np.random.normal(0, 5, len(pv_actual))
    pv_actual = np.maximum(pv_actual, 0)
    pv_forecast = pv_actual + np.random.normal(0, 5, len(pv_actual))
    
    demand_actual = 40 + 10 * np.sin((hour_of_day - 12) * np.pi / 12)
    demand_actual += np.random.normal(0, 3, len(demand_actual))
    demand_forecast = demand_actual + np.random.normal(0, 2, len(demand_actual))
    
    price = 100 + 50 * np.sin((hour_of_day - 12) * np.pi / 12)
    price += np.random.normal(0, 10, len(price))
    
    df = pd.DataFrame({
        'timestamp': timestamps,
        'pv_forecast': np.maximum(pv_forecast, 0),
        'pv_actual': np.maximum(pv_actual, 0),
        'demand_forecast': np.maximum(demand_forecast, 0),
        'demand_actual': np.maximum(demand_actual, 0),
        'price': np.maximum(price, 20),
    })
    
    logger.info(f"[OK] Generated {len(df)} sample data points ({days} days)")
    return df

# ========================================
# FORMATTING UTILITIES
# ========================================

def format_currency(value):
    """Format value as currency"""
    return f"€{value:.2f}"

def format_percentage(value):
    """Format value as percentage"""
    return f"{value:.2f}%"

def format_power(value):
    """Format power value"""
    return f"{value:.1f} kW"

def format_energy(value):
    """Format energy value"""
    return f"{value:.1f} kWh"

def print_summary(results_dict):
    """Print formatted summary of results"""
    print("\n" + "="*60)
    print("SIMULATION SUMMARY")
    print("="*60)
    
    for key, value in results_dict.items():
        if isinstance(value, float):
            if 'revenue' in key.lower() or 'gain' in key.lower():
                print(f"{key:.<40} {format_currency(value)}")
            elif 'pct' in key.lower():
                print(f"{key:.<40} {format_percentage(value)}")
            elif 'power' in key.lower():
                print(f"{key:.<40} {format_power(value)}")
            else:
                print(f"{key:.<40} {value:.4f}")
        else:
            print(f"{key:.<40} {value}")
    
    print("="*60 + "\n")

logger.info("[OK] Utilities module loaded")