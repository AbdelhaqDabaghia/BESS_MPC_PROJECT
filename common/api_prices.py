# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: common/api_prices.py
# DESCRIPTION: Fonctions pour récupérer les prix Day-Ahead via API ENTSO-E
# ═══════════════════════════════════════════════════════════════════════════════

import numpy as np
import requests
from datetime import datetime, timedelta
from typing import Optional, Dict, List
import logging

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
#                        CODES DE ZONES DE MARCHÉ
# ═══════════════════════════════════════════════════════════════════════════════

BIDDING_ZONES = {
    'LU': 'DE_LU',      # ⚠️ Luxembourg = zone Germany-Luxembourg!
    'DE': 'DE_LU',
    'FR': 'FR',
    'BE': 'BE',
    'NL': 'NL',
    'AT': 'AT',
    'CH': 'CH',
    'ES': 'ES',
    'PT': 'PT',
    'IT': 'IT_NORTH',
    'PL': 'PL',
    'CZ': 'CZ',
    'DK': 'DK_1',
    'SE': 'SE_1',
    'NO': 'NO_1',
    'FI': 'FI',
}

# URL de base de l'API
API_BASE_URL = "https://entsoe-api-latest.onrender.com"


# ═══════════════════════════════════════════════════════════════════════════════
#                        FONCTIONS API
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_prices_today(country: str = 'LU') -> Optional[np.ndarray]:
    """
    Récupère les prix Day-Ahead d'aujourd'hui via l'API.
    
    Endpoint: GET /prices/today?bzn={zone}
    
    Args:
        country: Code pays (LU, DE, FR, BE, etc.)
    
    Returns:
        Array de 96 prix (15 min) ou None si erreur
    """
    
    bzn = BIDDING_ZONES.get(country.upper(), country.upper())
    
    print(f"\n[API] Fetching Day-Ahead prices for today...")
    print(f"      Country: {country} → Bidding Zone: {bzn}")
    
    url = f"{API_BASE_URL}/prices/today?bzn={bzn}"
    
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        prices = _parse_entsoe_response(data)
        
        if prices is not None and len(prices) > 0:
            prices = _interpolate_to_96(prices)
            
            print(f"[OK] Fetched {len(prices)} price points")
            print(f"     Min: EUR {prices.min():.2f}/MWh")
            print(f"     Max: EUR {prices.max():.2f}/MWh")
            print(f"     Avg: EUR {prices.mean():.2f}/MWh")
            
            return prices
        else:
            print("[ERROR] No prices in response")
            return None
        
    except requests.exceptions.HTTPError as e:
        print(f"[ERROR] HTTP Error: {e}")
    except requests.exceptions.Timeout:
        print(f"[ERROR] Timeout")
    except requests.exceptions.RequestException as e:
        print(f"[ERROR] Request failed: {e}")
    except Exception as e:
        print(f"[ERROR] {e}")
    
    return None


def fetch_prices_tomorrow(country: str = 'LU') -> Optional[np.ndarray]:
    """
    Récupère les prix Day-Ahead de demain via l'API.
    
    Endpoint: GET /prices/tomorrow?bzn={zone}
    
    Note: Disponible généralement après 13h (après clearing du marché)
    """
    
    bzn = BIDDING_ZONES.get(country.upper(), country.upper())
    
    print(f"\n[API] Fetching Day-Ahead prices for tomorrow...")
    print(f"      Country: {country} → Bidding Zone: {bzn}")
    
    url = f"{API_BASE_URL}/prices/tomorrow?bzn={bzn}"
    
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        prices = _parse_entsoe_response(data)
        
        if prices is not None and len(prices) > 0:
            prices = _interpolate_to_96(prices)
            
            print(f"[OK] Fetched {len(prices)} price points for tomorrow")
            print(f"     Min: EUR {prices.min():.2f}/MWh")
            print(f"     Max: EUR {prices.max():.2f}/MWh")
            print(f"     Avg: EUR {prices.mean():.2f}/MWh")
            
            return prices
        
    except requests.exceptions.HTTPError as e:
        print(f"[ERROR] HTTP Error: {e}")
        if response.status_code == 404:
            print("       → Tomorrow's prices not available yet (published after ~13h)")
    except Exception as e:
        print(f"[ERROR] {e}")
    
    return None


def fetch_prices_range(country: str = 'LU', 
                       start_date: str = None, 
                       end_date: str = None) -> Optional[np.ndarray]:
    """
    Récupère les prix Day-Ahead pour une période donnée.
    
    Endpoint: GET /prices/range?bzn={zone}&start={date}&end={date}
    
    Args:
        country: Code pays
        start_date: Date début (YYYY-MM-DD)
        end_date: Date fin (YYYY-MM-DD)
    """
    
    bzn = BIDDING_ZONES.get(country.upper(), country.upper())
    
    if start_date is None:
        start_date = datetime.now().strftime('%Y-%m-%d')
    if end_date is None:
        end_date = start_date
    
    print(f"\n[API] Fetching Day-Ahead prices for range...")
    print(f"      Zone: {bzn}, From: {start_date}, To: {end_date}")
    
    url = f"{API_BASE_URL}/prices/range?bzn={bzn}&start={start_date}&end={end_date}"
    
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        prices = _parse_entsoe_response(data)
        
        if prices is not None:
            print(f"[OK] Fetched {len(prices)} price points")
            return prices
        
    except Exception as e:
        print(f"[ERROR] {e}")
    
    return None


def _parse_entsoe_response(data) -> Optional[np.ndarray]:
    """
    Parse la réponse de l'API ENTSO-E.
    
    Formats supportés:
    
    1. Dict avec 'data':
       {"data": [{"Time": "...", "Price (EUR/MWh)": 99.9}, ...]}
    
    2. Liste de dicts:
       [{"Time": "...", "Price (EUR/MWh)": 99.9}, ...]
    
    3. Liste de valeurs:
       [99.9, 100.2, ...]
    """
    
    try:
        # ─────────────────────────────────────────────────────────────
        # Format 1: Dict avec clé 'data'
        # ─────────────────────────────────────────────────────────────
        if isinstance(data, dict) and 'data' in data:
            return _parse_entsoe_response(data['data'])  # Récursif
        
        # ─────────────────────────────────────────────────────────────
        # Format 2 & 3: Liste
        # ─────────────────────────────────────────────────────────────
        if isinstance(data, list) and len(data) > 0:
            first_entry = data[0]
            
            # Format 3: Liste de nombres directement
            if isinstance(first_entry, (int, float)):
                return np.array(data, dtype=float)
            
            # Format 2: Liste de dicts
            if isinstance(first_entry, dict):
                # Clés possibles pour le prix (ordre de priorité)
                price_keys = [
                    'Price (EUR/MWh)',  # Format DE_LU
                    'price',
                    'Price',
                    'value',
                    'Value',
                    'EUR/MWh',
                    'amount',
                    'Amount',
                ]
                
                # Trouver la clé du prix
                price_key = None
                for key in price_keys:
                    if key in first_entry:
                        price_key = key
                        break
                
                if price_key:
                    prices = []
                    for entry in data:
                        val = entry.get(price_key)
                        if val is not None:
                            prices.append(float(val))
                    
                    if len(prices) > 0:
                        logger.debug(f"Parsed {len(prices)} prices using key '{price_key}'")
                        return np.array(prices, dtype=float)
                
                # Si pas de clé standard, afficher les clés disponibles
                logger.warning(f"No price key found. Available keys: {list(first_entry.keys())}")
                
                # Dernière tentative: prendre la première valeur numérique
                for key, val in first_entry.items():
                    if isinstance(val, (int, float)) and 'time' not in key.lower():
                        logger.info(f"Using fallback key: '{key}'")
                        prices = [entry.get(key, 0) for entry in data]
                        return np.array(prices, dtype=float)
        
        logger.warning(f"Could not parse response. Type: {type(data)}")
        return None
        
    except Exception as e:
        logger.error(f"Error parsing response: {e}")
        return None


def _interpolate_to_96(prices: np.ndarray) -> np.ndarray:
    """Interpole les prix à 96 pas de temps (15 min)"""
    
    n = len(prices)
    
    if n >= 96:
        return prices[:96]
    if n == 24:
        return np.repeat(prices, 4)
    if n == 48:
        return np.repeat(prices, 2)
    
    # Interpolation linéaire pour autres cas
    x_old = np.linspace(0, 1, n)
    x_new = np.linspace(0, 1, 96)
    return np.interp(x_new, x_old, prices)


# ═══════════════════════════════════════════════════════════════════════════════
#                        PRIX SYNTHÉTIQUES (FALLBACK)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_synthetic_prices(base_price: float = 80, 
                             volatility: float = 40,
                             seed: Optional[int] = None) -> np.ndarray:
    """
    Génère des prix synthétiques réalistes basés sur patterns européens.
    
    Pattern typique:
    - Prix bas la nuit (0h-6h): ~50-70 EUR/MWh
    - Pic matin (7h-9h): ~90-120 EUR/MWh
    - Creux midi solaire (12h-14h): ~70-90 EUR/MWh
    - Pic soir (17h-21h): ~100-150 EUR/MWh
    """
    
    if seed is not None:
        np.random.seed(seed)
    
    t = np.arange(96)
    hours = t / 4
    
    # Composantes du pattern journalier
    daily_cycle = volatility * 0.5 * np.sin(2 * np.pi * (hours - 6) / 24)
    morning_peak = volatility * 0.4 * np.exp(-((hours - 8) ** 2) / 4)
    evening_peak = volatility * 0.7 * np.exp(-((hours - 19) ** 2) / 6)
    solar_dip = -volatility * 0.2 * np.exp(-((hours - 13) ** 2) / 8)
    noise = np.random.normal(0, volatility * 0.15, 96)
    
    prices = base_price + daily_cycle + morning_peak + evening_peak + solar_dip + noise
    prices = np.clip(prices, 10, 500)
    
    print(f"\n[SYNTHETIC] Generated 96 synthetic prices")
    print(f"            Min: EUR {prices.min():.2f}/MWh")
    print(f"            Max: EUR {prices.max():.2f}/MWh")
    print(f"            Avg: EUR {prices.mean():.2f}/MWh")
    
    return prices


# ═══════════════════════════════════════════════════════════════════════════════
#                        FONCTION PRINCIPALE
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_day_ahead_prices(country: str = 'LU', 
                           use_fallback: bool = True,
                           seed: Optional[int] = None) -> np.ndarray:
    """
    Récupère les prix Day-Ahead, avec fallback sur prix synthétiques.
    
    Args:
        country: Code pays (LU, DE, FR, BE, etc.)
        use_fallback: Si True, génère des prix synthétiques si API échoue
        seed: Seed pour reproductibilité des prix synthétiques
    
    Returns:
        Array de 96 prix (15 min)
    
    Example:
        >>> prices = fetch_day_ahead_prices('LU')
        >>> print(f"Prix: {prices.min():.0f} - {prices.max():.0f} EUR/MWh")
    """
    
    # Essayer l'API
    prices = fetch_prices_today(country)
    
    if prices is not None:
        return prices
    
    # Fallback
    if use_fallback:
        print("[FALLBACK] Using synthetic prices")
        return generate_synthetic_prices(seed=seed)
    
    raise RuntimeError(f"Failed to fetch prices for {country} and fallback disabled")


# ═══════════════════════════════════════════════════════════════════════════════
#                        TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    
    print("\n" + "="*80)
    print("TEST API PRICES - ENTSO-E Day-Ahead")
    print("="*80)
    
    # Test 1: Prix aujourd'hui
    print("\n" + "─"*60)
    print("Test 1: Prix aujourd'hui (Luxembourg/DE_LU)")
    print("─"*60)
    
    prices_today = fetch_prices_today('LU')
    
    if prices_today is not None:
        print(f"\n✅ Succès! {len(prices_today)} prix récupérés")
        print(f"   Premiers prix: {prices_today[:4]}")
        print(f"   Derniers prix: {prices_today[-4:]}")
    else:
        print("\n❌ Échec API - test avec prix synthétiques")
        prices_today = generate_synthetic_prices(seed=42)
    
    # Test 2: Prix demain
    print("\n" + "─"*60)
    print("Test 2: Prix demain (Luxembourg/DE_LU)")
    print("─"*60)
    
    prices_tomorrow = fetch_prices_tomorrow('LU')
    
    if prices_tomorrow is not None:
        print(f"\n✅ Succès! {len(prices_tomorrow)} prix récupérés")
    else:
        print("\n⚠️  Prix de demain pas encore disponibles (normal avant ~13h)")
    
    # Test 3: Fonction principale avec fallback
    print("\n" + "─"*60)
    print("Test 3: Fonction principale fetch_day_ahead_prices()")
    print("─"*60)
    
    prices = fetch_day_ahead_prices('LU')
    print(f"\n✅ Obtenu {len(prices)} prix")
    
    # Test 4: Autres pays
    print("\n" + "─"*60)
    print("Test 4: Autres pays")
    print("─"*60)
    
    for country in ['FR', 'BE', 'NL']:
        prices = fetch_prices_today(country)
        status = "✅" if prices is not None else "❌"
        count = len(prices) if prices is not None else 0
        print(f"  {status} {country}: {count} prix")
    
    print("\n" + "="*80)
    print("TEST COMPLETE")
    print("="*80)