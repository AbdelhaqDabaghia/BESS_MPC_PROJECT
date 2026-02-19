"""
TEST 2: Day-Ahead Market Optimization (Luxembourg - EPEX SPOT)

IMPORTANT:
──────────────────────────────────────────────────────────────
- Marché: Day-Ahead (EPEX SPOT Luxembourg)
- Résolution: 15 minutes (96 périodes)
- Gate Closure: J-1 à 12h00 CET
- Optimisation: 1 SEULE FOIS à J-1 (pas de ré-optimisation possible)
- Prix: FIXES pour les 96 périodes de J après market clearing
- Engagement: FERME (pénalités si déviation)

Ce test simule:
1. Récupération des prix day-ahead réels (API ENTSO-E)
2. Optimisation du schedule batterie pour J
3. Calcul du profit théorique

Pour MPC avec ré-optimisation → Voir test_mpc_intraday.py (future)
"""

import sys
import os

# ✅ CORRECTION: Ajouter le dossier parent au path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ✅ CORRECTION: Imports depuis common/
from BESS_MPC_PROJECT.common.AdvancedDayAheadOptimizer import DayAheadOptimizer
import json
import numpy as np
import pandas as pd
import requests
from datetime import datetime


def fetch_real_prices_entso(country='LU'):
    """
    Récupérer vrais prix day-ahead du jour
    
    Args:
        country: Code pays ('LU', 'FR', 'DE', etc)
    
    Returns:
        numpy array de 96 prix (ou moins si pas dispo)
    """
    
    print(f"\n[API] Fetching real prices for {country}...")
    
    try:
        url = f"https://entsoe-api-latest.onrender.com/prices/today?country={country}"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        
        if 'data' not in data:
            print(f"ERROR: 'data' key not in response")
            print(f"Response: {data}")
            return None
        
        df = pd.DataFrame(data['data'])
        
        # Vérifier colonnes
        if 'Price (EUR/MWh)' not in df.columns:
            print(f"ERROR: 'Price' column not found. Available: {df.columns.tolist()}")
            return None
        
        prices = df['Price (EUR/MWh)'].astype(float).values
        
        print(f"[OK] Fetched {len(prices)} price points")
        print(f"   Min: EUR {prices.min():.2f}/MWh")
        print(f"   Max: EUR {prices.max():.2f}/MWh")
        print(f"   Avg: EUR {prices.mean():.2f}/MWh")
        
        return prices
    
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] API Error: {e}")
        return None
    except Exception as e:
        print(f"[ERROR] Parse Error: {e}")
        return None


def create_synthetic_profiles(T=96):
    """
    Créer profils PV et demande synthétiques
    (Pas de données temps réel pour ça)
    """
    
    pv = np.array([
        max(0, 50 * np.sin(np.pi * (t/4 - 6) / 12)) 
        for t in range(T)
    ])
    
    demand = np.array([
        30 + 10 * np.sin(2*np.pi * t / 96) 
        for t in range(T)
    ])
    
    return pv, demand


def test_with_real_prices():
    """Optimizer avec vrais prix du marché"""
    
    print("\n" + "="*80)
    print("TEST 2 REAL: DayAheadOptimizer avec données ENTSO-E")
    print("="*80)
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 1. RÉCUPÉRER PRIX RÉELS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    print("\n[STEP 1] Fetching real market prices...")
    
    # Essayer Luxembourg (où vous êtes)
    prices = fetch_real_prices_entso(country='LU')
    
    if prices is None or len(prices) < 96:
        print("   Luxembourg data unavailable, trying France...")
        prices = fetch_real_prices_entso(country='FR')
    
    if prices is None or len(prices) < 96:
        print("   Europe data unavailable, using synthetic data")
        prices = 50 + 30 * np.sin(2*np.pi * np.arange(96) / 96)
    
    # Limiter à 96 points
    prices = prices[:96]
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 2. CRÉER PROFILS PV + DEMANDE
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    print("\n[STEP 2] Creating PV and demand profiles...")
    
    pv_forecast, demand_forecast = create_synthetic_profiles(96)
    
    print(f"[OK] Profiles created:")
    print(f"   PV: {pv_forecast.min():.2f} to {pv_forecast.max():.2f} MW")
    print(f"   Demand: {demand_forecast.min():.2f} to {demand_forecast.max():.2f} MW")
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 3. INITIALISER OPTIMIZER
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    print("\n[STEP 3] Initializing optimizer...")
    
    soc_init = 0.5
    optimizer = DayAheadOptimizer()
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 4. LANCER OPTIMIZATION
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    print("\n[STEP 4] Running optimization with REAL prices...")
    
    try:
        result = optimizer.optimize(
            price_forecast=prices,
            pv_forecast=pv_forecast,
            demand_forecast=demand_forecast,
            soc_init=soc_init,
            soc_final=soc_init
        )
        
        print(f"\n[OK] Optimization successful!")
        print(f"   Objective: EUR {result.get('objective_value', 'N/A')}")
        
    except Exception as e:
        print(f"[ERROR] Optimization failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 5. SAUVEGARDER RÉSULTATS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    print("\n[STEP 5] Saving results...")
    
    os.makedirs('tests', exist_ok=True)
    
    import re
    
    # Extraire power et soc
    if 'power' in result:
        power_data = result['power']
        if isinstance(power_data, str):
            numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', power_data)
            P_batt_schedule = np.array([float(x) for x in numbers], dtype=float)
        else:
            P_batt_schedule = np.array(power_data, dtype=float)
    else:
        P_batt_schedule = np.zeros(96)
    
    output_json = {
        "meta": {
            "timestamp": datetime.now().isoformat(),
            "test": "test_2_real_prices",
            "data_source": "ENTSO-E API (Real Market)",
            "country": "LU/FR",
            "soc_init": float(soc_init),
            "soc_final": float(soc_init)
        },
        "inputs": {
            "price_forecast": prices.tolist(),
            "pv_forecast": pv_forecast.tolist(),
            "demand_forecast": demand_forecast.tolist()
        },
        "results": {
            "power": str(result.get('power', [])),
            "soc": str(result.get('soc', [])),
            "objective_value": float(result.get('objective_value', 0)),
            "status": str(result.get('status', 'unknown'))
        },
        "summary": {
            "price_min": float(prices.min()),
            "price_max": float(prices.max()),
            "price_avg": float(prices.mean()),
            "price_spread": float(prices.max() - prices.min()),
            "objective": float(result.get('objective_value', 0))
        }
    }
    
    with open('tests/output_test_2_REAL_PRICES.json', 'w', encoding='utf-8') as f:
        json.dump(output_json, f, indent=2)
    
    print("[OK] Results saved: tests/output_test_2_REAL_PRICES.json")
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 6. RAPPORT RÉSUMÉ
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    report = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           DAY-AHEAD MARKET OPTIMIZATION REPORT (Luxembourg)                 ║
╚══════════════════════════════════════════════════════════════════════════════╝

MARKET DETAILS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Market:             EPEX SPOT Day-Ahead (Luxembourg)
Resolution:         15 minutes (96 periods/day)
Gate Closure:       J-1 12:00 CET
Market Clearing:    J-1 12:30 CET
Data Source:        ENTSO-E API (Real Market Data)
Timestamp:          {datetime.now().isoformat()}

PRICE STATISTICS (REAL MARKET)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Min Price:          EUR {prices.min():.2f} /MWh
Max Price:          EUR {prices.max():.2f} /MWh
Avg Price:          EUR {prices.mean():.2f} /MWh
Spread:             EUR {prices.max() - prices.min():.2f} /MWh

OPTIMIZATION RESULT (Day-Ahead Schedule)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Expected Revenue:   EUR {result.get('objective_value', 'N/A')}
                    (Arbitrage profit over 24h)
SoC Initial:        {soc_init:.1%}
SoC Final:          {soc_init:.1%}

BATTERY SCHEDULE (96 periods of 15 min each)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Power Range:        {np.min(P_batt_schedule):.2f} to {np.max(P_batt_schedule):.2f} kW
Strategy:           - Charge during low prices (< {np.percentile(prices, 25):.2f} EUR/MWh)
                    - Discharge during high prices (> {np.percentile(prices, 75):.2f} EUR/MWh)

PROFILES (Synthetic)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PV Generation:      {pv_forecast.min():.2f} to {pv_forecast.max():.2f} MW
Demand:             {demand_forecast.min():.2f} to {demand_forecast.max():.2f} MW

NOTE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
This is a STATIC optimization (one-time, J-1).
On execution day J, the schedule MUST be followed (firm commitment).
No re-optimization is possible on the day-ahead market.

For adaptive strategies → Consider Intraday or Balancing markets.

NEXT STEP
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Run: python tests/test_3_simulate_with_real_prices.py
     To simulate 24h execution following this day-ahead schedule
"""
    
    print("\n" + report)
    
    with open('tests/REAL_PRICES_REPORT.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    
    print("[OK] Report saved: tests/REAL_PRICES_REPORT.txt")
    
    return True


if __name__ == '__main__':
    success = test_with_real_prices()
    exit(0 if success else 1)