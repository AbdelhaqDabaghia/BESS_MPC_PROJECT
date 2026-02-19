# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: common/data_sources.py
# DESCRIPTION: Sources de données RÉELLES - Day-Ahead ET Intraday
# ═══════════════════════════════════════════════════════════════════════════════

import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
from typing import Optional, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════════
#                        CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

ENERGY_CHARTS_ZONES = {
    'DE_LU': 'DE-LU', 'DE': 'DE-LU', 'LU': 'DE-LU',
    'FR': 'FR', 'AT': 'AT', 'CH': 'CH',
    'BE': 'BE', 'NL': 'NL', 'PL': 'PL',
    'CZ': 'CZ', 'DK': 'DK1', 'SE': 'SE1',
    'NO': 'NO1', 'IT': 'IT-North',
}


# ═══════════════════════════════════════════════════════════════════════════════
#                    ENERGY-CHARTS CLIENT (Day-Ahead + Intraday)
# ═══════════════════════════════════════════════════════════════════════════════

class EnergyChartsClient:
    """
    Client pour Energy-Charts.info (Fraunhofer ISE).
    
    ✅ GRATUIT, pas de token
    ✅ Day-Ahead ET Intraday disponibles
    ✅ Données: DE, FR, AT, BE, NL, CH, PL, CZ, etc.
    
    API Documentation: https://api.energy-charts.info/
    """
    
    BASE_URL = "https://api.energy-charts.info"
    
    def get_day_ahead_prices(self, zone: str = 'DE_LU', 
                              start: str = None, end: str = None) -> pd.DataFrame:
        """
        Récupère les prix Day-Ahead.
        
        Endpoint: /price?bzn=XX
        """
        
        ec_zone = ENERGY_CHARTS_ZONES.get(zone.upper(), 'DE-LU')
        
        if start is None:
            start = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
        if end is None:
            end = datetime.now().strftime('%Y-%m-%d')
        
        print(f"\n[Energy-Charts] Fetching DAY-AHEAD prices for {ec_zone}...")
        print(f"                Period: {start} to {end}")
        
        url = f"{self.BASE_URL}/price"
        params = {
            'bzn': ec_zone,
            'start': start,
            'end': end,
        }
        
        return self._fetch_and_parse(url, params)
    
    def get_intraday_prices(self, zone: str = 'DE_LU',
                            start: str = None, end: str = None) -> pd.DataFrame:
        """
        Récupère les prix INTRADAY (continuous trading).
        
        Energy-Charts fournit plusieurs types de prix Intraday:
        - Intraday Auction (ID1, ID3)
        - Intraday Continuous (VWAP - Volume Weighted Average Price)
        
        Endpoint: /price?bzn=XX (avec paramètres différents)
        """
        
        ec_zone = ENERGY_CHARTS_ZONES.get(zone.upper(), 'DE-LU')
        
        if start is None:
            start = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
        if end is None:
            end = datetime.now().strftime('%Y-%m-%d')
        
        print(f"\n[Energy-Charts] Fetching INTRADAY prices for {ec_zone}...")
        print(f"                Period: {start} to {end}")
        
        # Essayer l'endpoint Intraday
        # Energy-Charts stocke les prix Intraday dans des champs différents
        url = f"{self.BASE_URL}/price"
        params = {
            'bzn': ec_zone,
            'start': start,
            'end': end,
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                
                # Chercher les données Intraday dans la réponse
                # Energy-Charts peut avoir: 'price' (DA), 'price_intraday', etc.
                
                intraday_keys = ['price_intraday', 'intraday', 'id_price', 
                                'intraday_continuous', 'intraday_vwap']
                
                price_data = None
                used_key = None
                
                for key in intraday_keys:
                    if key in data and data[key] is not None:
                        price_data = data[key]
                        used_key = key
                        break
                
                if price_data is not None and 'unix_seconds' in data:
                    df = self._parse_price_data(data['unix_seconds'], price_data)
                    if len(df) > 0:
                        print(f"[OK] Retrieved {len(df)} INTRADAY prices (field: {used_key})")
                        return df
                
                # Si pas de champ Intraday spécifique, on n'a pas de données ID
                print("[INFO] No separate Intraday data in API response")
                print("       → Will use simulated Intraday based on Day-Ahead")
                
        except Exception as e:
            print(f"[ERROR] {e}")
        
        return pd.DataFrame()
    
    def get_all_prices(self, zone: str = 'DE_LU',
                       start: str = None, end: str = None) -> Dict[str, pd.DataFrame]:
        """
        Récupère TOUS les types de prix disponibles.
        
        Returns:
            Dict avec 'day_ahead', 'intraday' (si disponible)
        """
        
        ec_zone = ENERGY_CHARTS_ZONES.get(zone.upper(), 'DE-LU')
        
        if start is None:
            start = (datetime.now() - timedelta(days=7)).strftime('%Y-%m-%d')
        if end is None:
            end = datetime.now().strftime('%Y-%m-%d')
        
        print(f"\n[Energy-Charts] Fetching ALL prices for {ec_zone}...")
        print(f"                Period: {start} to {end}")
        
        url = f"{self.BASE_URL}/price"
        params = {
            'bzn': ec_zone,
            'start': start,
            'end': end,
        }
        
        result = {
            'day_ahead': pd.DataFrame(),
            'intraday': pd.DataFrame(),
            'source': 'Energy-Charts (Fraunhofer ISE)'
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                
                # Afficher les clés disponibles pour debug
                print(f"[DEBUG] Available fields: {list(data.keys())}")
                
                timestamps = data.get('unix_seconds', [])
                
                # Day-Ahead
                if 'price' in data:
                    result['day_ahead'] = self._parse_price_data(timestamps, data['price'])
                    print(f"[OK] Day-Ahead: {len(result['day_ahead'])} prices")
                
                # Intraday - chercher différentes clés possibles
                intraday_found = False
                for key in ['price_intraday', 'intraday_continuous', 'intraday_vwap', 
                           'intraday', 'id3_price', 'id1_price']:
                    if key in data and data[key] is not None:
                        # Vérifier que ce n'est pas que des None
                        if any(v is not None for v in data[key]):
                            result['intraday'] = self._parse_price_data(timestamps, data[key])
                            if len(result['intraday']) > 0:
                                print(f"[OK] Intraday ({key}): {len(result['intraday'])} prices")
                                intraday_found = True
                                break
                
                if not intraday_found:
                    print("[INFO] No real Intraday data available")
                    print("       Available fields:", [k for k in data.keys() if 'price' in k.lower()])
            
            else:
                print(f"[ERROR] HTTP {response.status_code}")
                
        except Exception as e:
            print(f"[ERROR] {e}")
        
        return result

    def get_load(self, zone: str = 'DE_LU',
                 start: str = None, end: str = None) -> pd.DataFrame:
        """Récupère la charge (load)."""
        ec_zone = ENERGY_CHARTS_ZONES.get(zone.upper(), 'DE-LU')
        url = f"{self.BASE_URL}/load"
        params = {'bzn': ec_zone, 'start': start, 'end': end}
        
        try:
            response = requests.get(url, params=params, timeout=30)
            if response.status_code == 200:
                data = response.json()
                if 'unix_seconds' in data and 'load' in data:
                    return self._parse_generic_data(data['unix_seconds'], data['load'], 'load_forecast')
        except Exception as e:
            print(f"[Error Load] {e}")
        return pd.DataFrame()

    def get_renewables_forecast(self, zone: str = 'DE_LU',
                                start: str = None, end: str = None) -> pd.DataFrame:
        """Récupère les prévisions éolien/solaire."""
        ec_zone = ENERGY_CHARTS_ZONES.get(zone.upper(), 'DE-LU')
        url = f"{self.BASE_URL}/wind_solar_forecast"
        params = {'bzn': ec_zone, 'start': start, 'end': end}
        
        try:
            response = requests.get(url, params=params, timeout=30)
            if response.status_code == 200:
                data = response.json()
                # data['wind_onshore'], data['wind_offshore'], data['solar']
                df = pd.DataFrame({'timestamp': [pd.Timestamp(ts, unit='s') for ts in data['unix_seconds']]})
                if 'wind_onshore' in data: df['wind_onshore_forecast'] = data['wind_onshore']
                if 'wind_offshore' in data: df['wind_offshore_forecast'] = data['wind_offshore']
                if 'solar' in data: df['solar_forecast'] = data['solar']
                return df
        except Exception as e:
            print(f"[Error Renewables] {e}")
        return pd.DataFrame()

    def _parse_generic_data(self, timestamps, values, col_name):
        return pd.DataFrame({
            'timestamp': [pd.Timestamp(ts, unit='s') for ts in timestamps],
            col_name: values
        })

    def _fetch_and_parse(self, url: str, params: dict) -> pd.DataFrame:
        """Fetch et parse une réponse de prix."""
        
        try:
            response = requests.get(url, params=params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                
                if 'unix_seconds' in data and 'price' in data:
                    df = self._parse_price_data(data['unix_seconds'], data['price'])
                    if len(df) > 0:
                        print(f"[OK] Retrieved {len(df)} prices")
                        print(f"     Range: {df['price'].min():.2f} - {df['price'].max():.2f} EUR/MWh")
                        return df
            
            print(f"[ERROR] HTTP {response.status_code}")
            
        except Exception as e:
            print(f"[ERROR] {e}")
        
        return pd.DataFrame()
    
    def _parse_price_data(self, timestamps: list, prices: list) -> pd.DataFrame:
        """Parse les données de prix."""
        
        data = []
        for ts, p in zip(timestamps, prices):
            if p is not None:
                try:
                    timestamp = pd.Timestamp(ts, unit='s', tz='UTC')
                    data.append({
                        'timestamp': timestamp.tz_localize(None),
                        'price': float(p)
                    })
                except:
                    continue
        
        if len(data) > 0:
            df = pd.DataFrame(data)
            df = df.sort_values('timestamp').reset_index(drop=True)
            return df
        
        return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
#                    SMARD CLIENT (Day-Ahead + Intraday)
# ═══════════════════════════════════════════════════════════════════════════════

class SMARDClient:
    """
    Client pour SMARD.de (Bundesnetzagentur).
    
    ✅ GRATUIT
    ✅ Day-Ahead ET Intraday
    ⚠️ Allemagne uniquement
    """
    
    # Filter IDs
    FILTER_DA = 4169      # Day-Ahead
    FILTER_ID = 5078      # Intraday
    
    def get_day_ahead_prices(self, start: datetime = None, 
                              end: datetime = None) -> pd.DataFrame:
        """Récupère les prix Day-Ahead."""
        return self._get_prices(self.FILTER_DA, "DAY-AHEAD", start, end)
    
    def get_intraday_prices(self, start: datetime = None,
                            end: datetime = None) -> pd.DataFrame:
        """Récupère les prix INTRADAY."""
        return self._get_prices(self.FILTER_ID, "INTRADAY", start, end)
    
    def _get_prices(self, filter_id: int, price_type: str,
                    start: datetime = None, end: datetime = None) -> pd.DataFrame:
        """Récupère les prix depuis SMARD."""
        
        if start is None:
            start = datetime.now() - timedelta(days=7)
        if end is None:
            end = datetime.now()
        
        print(f"\n[SMARD] Fetching {price_type} prices...")
        print(f"        Period: {start.date()} to {end.date()}")
        
        # Début de semaine
        week_start = start - timedelta(days=start.weekday())
        week_start = week_start.replace(hour=0, minute=0, second=0, microsecond=0)
        
        all_data = []
        current_week = week_start
        
        while current_week <= end + timedelta(days=7):
            ts_ms = int(current_week.timestamp() * 1000)
            url = f"https://www.smard.de/app/chart_data/{filter_id}/DE/{filter_id}_DE_hour_{ts_ms}.json"
            
            try:
                response = requests.get(url, timeout=15)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    if 'series' in data:
                        for point in data['series']:
                            if isinstance(point, list) and len(point) >= 2:
                                ts, price = point[0], point[1]
                                if price is not None:
                                    timestamp = pd.Timestamp(ts, unit='ms')
                                    ts_naive = timestamp.to_pydatetime().replace(tzinfo=None)
                                    if start <= ts_naive <= end:
                                        all_data.append({
                                            'timestamp': timestamp,
                                            'price': price
                                        })
            except:
                pass
            
            current_week += timedelta(days=7)
        
        if len(all_data) > 0:
            df = pd.DataFrame(all_data)
            df = df.sort_values('timestamp').drop_duplicates('timestamp').reset_index(drop=True)
            print(f"[OK] Retrieved {len(df)} {price_type} prices")
            print(f"     Range: {df['price'].min():.2f} - {df['price'].max():.2f} EUR/MWh")
            return df
        
        print(f"[WARNING] No {price_type} data from SMARD")
        return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
#                    SIMULATEUR INTRADAY (Fallback)
# ═══════════════════════════════════════════════════════════════════════════════

class IntradaySimulator:
    """
    Simule les prix Intraday à partir des prix Day-Ahead.
    
    Utilisé UNIQUEMENT si les vraies données Intraday ne sont pas disponibles.
    
    Le modèle est calibré sur des données historiques:
    - Volatilité: ~8-15% autour du DA
    - Mean-reversion vers DA
    - Spread bid-ask: ~2% du prix
    """
    
    def __init__(self, volatility: float = 0.10, mean_reversion: float = 0.15):
        self.volatility = volatility
        self.mean_reversion = mean_reversion
    
    def simulate(self, prices_da: np.ndarray, seed: int = 42) -> Dict[str, np.ndarray]:
        """
        Simule les prix Intraday.
        
        Returns:
            Dict avec 'mid', 'bid', 'ask', 'spread', 'is_simulated'
        """
        
        np.random.seed(seed)
        n = len(prices_da)
        
        # Process Ornstein-Uhlenbeck autour de DA
        deviation = np.zeros(n)
        
        for t in range(1, n):
            # Mean reversion vers 0
            drift = -self.mean_reversion * deviation[t-1]
            # Shock aléatoire proportionnel au prix
            shock = self.volatility * prices_da[t] * np.random.normal(0, 1)
            deviation[t] = deviation[t-1] + drift + shock
        
        prices_mid = prices_da + deviation
        prices_mid = np.clip(prices_mid, 10, 1000)
        
        # Spread bid-ask (~2% du prix)
        spread = 0.02 * prices_mid
        
        return {
            'mid': prices_mid,
            'bid': prices_mid + spread / 2,
            'ask': prices_mid - spread / 2,
            'spread': spread,
            'is_simulated': True,
            'max_price': np.max(prices_mid),
            'min_price': np.min(prices_mid)
        }


# ═══════════════════════════════════════════════════════════════════════════════
#                    LOADER UNIFIÉ
# ═══════════════════════════════════════════════════════════════════════════════

class PriceDataLoader:
    """
    Chargeur unifié pour prix Day-Ahead ET Intraday.
    
    Essaie d'abord les vraies données, puis simule si nécessaire.
    """
    
    def __init__(self):
        self.energy_charts = EnergyChartsClient()
        self.smard = SMARDClient()
        self.simulator = IntradaySimulator()
        
        self.source_da = None
        self.source_id = None
    
    def load_all_prices(self, zone: str = 'DE_LU', n_days: int = 7) -> Dict:
        """
        Charge les prix Day-Ahead ET Intraday.
        
        Returns:
            Dict avec:
            - 'day_ahead': DataFrame
            - 'intraday': DataFrame ou Dict (simulé)
            - 'source_da': source utilisée pour DA
            - 'source_id': source utilisée pour ID
            - 'is_id_simulated': bool
        """
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=n_days)
        
        print("\n" + "="*70)
        print(f"CHARGEMENT PRIX: {zone} | {n_days} jours")
        print(f"Période: {start_date.date()} → {end_date.date()}")
        print("="*70)
        
        result = {
            'day_ahead': pd.DataFrame(),
            'intraday': None,
            'source_da': None,
            'source_id': None,
            'is_id_simulated': True
        }
        
        # ─────────────────────────────────────────────────────────
        # 1. CHARGER DAY-AHEAD
        # ─────────────────────────────────────────────────────────
        
        print("\n" + "─"*50)
        print("ÉTAPE 1: Chargement Day-Ahead")
        print("─"*50)
        
        # Essayer Energy-Charts
        df_da = self.energy_charts.get_day_ahead_prices(
            zone,
            start_date.strftime('%Y-%m-%d'),
            end_date.strftime('%Y-%m-%d')
        )
        
        if len(df_da) > 0:
            result['day_ahead'] = df_da
            result['source_da'] = "Energy-Charts"
        else:
            # Essayer SMARD
            if zone.upper() in ['DE_LU', 'DE', 'LU']:
                df_da = self.smard.get_day_ahead_prices(start_date, end_date)
                if len(df_da) > 0:
                    result['day_ahead'] = df_da
                    result['source_da'] = "SMARD"
        
        if len(result['day_ahead']) == 0:
            # Fallback synthétique
            result['day_ahead'] = generate_synthetic_prices(n_days, seed=42)
            result['source_da'] = "Synthetic"
        
        # ─────────────────────────────────────────────────────────
        # 2. CHARGER INTRADAY (RÉEL si disponible)
        # ─────────────────────────────────────────────────────────
        
        print("\n" + "─"*50)
        print("ÉTAPE 2: Chargement Intraday")
        print("─"*50)
        
        # ÉTAPE 2: Chargement Intraday

# ✅ FORCER Energy-Charts pour Intraday
        df_id = self.energy_charts.get_intraday_prices(
           zone,
           start_date.strftime('%Y-%m-%d'),
           end_date.strftime('%Y-%m-%d')
         )

        if len(df_id) > 0:
          result['intraday'] = df_id
          result['source_id'] = "Energy-Charts (REAL)"
          result['is_id_simulated'] = False
          print(f"\n✅ VRAIES données Intraday Energy-Charts!")
        else:
    # Fallback SMARD
          if zone.upper() in ['DE_LU', 'DE', 'LU']:
             df_id = self.smard.get_intraday_prices(start_date, end_date)
        
             if len(df_id) > 0:
                result['intraday'] = df_id
                result['source_id'] = "SMARD (REAL)"
                result['is_id_simulated'] = False
                print(f"\n✅ VRAIES données Intraday chargées!")
        
        # Si pas de vraies données ID, simuler
        if result['intraday'] is None or (isinstance(result['intraday'], pd.DataFrame) and len(result['intraday']) == 0):
            print("\n[INFO] Pas de vraies données Intraday, simulation...")
            
            prices_da = result['day_ahead']['price'].values
            result['intraday'] = self.simulator.simulate(prices_da, seed=42)
            result['source_id'] = "Simulated (based on DA)"
            result['is_id_simulated'] = True
        
        # ─────────────────────────────────────────────────────────
        # 3. RÉSUMÉ
        # ─────────────────────────────────────────────────────────
        
        print("\n" + "─"*50)
        print("RÉSUMÉ CHARGEMENT")
        print("─"*50)
        print(f"  Day-Ahead: {len(result['day_ahead'])} prix ({result['source_da']})")
        
        if isinstance(result['intraday'], pd.DataFrame):
            print(f"  Intraday:  {len(result['intraday'])} prix ({result['source_id']})")
        else:
            print(f"  Intraday:  {len(result['intraday']['mid'])} prix ({result['source_id']})")
        
        if result['is_id_simulated']:
            print("\n  ⚠️  Intraday = SIMULÉ (pas de vraies données disponibles)")
        else:
            print("\n  ✅ Intraday = RÉEL (vraies données de marché)")
        
        self.source_da = result['source_da']
        self.source_id = result['source_id']
        
        return result
    
    def load_prices(self, zone: str = 'DE_LU', n_days: int = 7) -> pd.DataFrame:
        """
        Charge uniquement les prix Day-Ahead (pour compatibilité).
        """
        
        result = self.load_all_prices(zone, n_days)
        return result['day_ahead']
    
    def load_today(self, zone: str = 'DE_LU') -> np.ndarray:
        """Charge les prix d'aujourd'hui."""
        
        today = datetime.now().strftime('%Y-%m-%d')
        df = self.energy_charts.get_day_ahead_prices(zone, start=today, end=today)
        
        if len(df) > 0:
            self.source_da = "Energy-Charts"
            return to_numpy_96(df)
        
        df = generate_synthetic_prices(n_days=1, seed=42)
        self.source_da = "Synthetic"
        return to_numpy_96(df)


# ═══════════════════════════════════════════════════════════════════════════════
#                    PRIX SYNTHÉTIQUES
# ═══════════════════════════════════════════════════════════════════════════════

def generate_synthetic_prices(n_days: int = 1, 
                              base_price: float = 100,
                              volatility: float = 40,
                              seed: int = 42) -> pd.DataFrame:
    """Génère des prix synthétiques réalistes."""
    
    np.random.seed(seed)
    
    print(f"\n[SYNTHETIC] Generating {n_days} days of prices...")
    
    all_data = []
    start_date = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    start_date = start_date - timedelta(days=n_days - 1)
    
    for day in range(n_days):
        date = start_date + timedelta(days=day)
        t = np.arange(96)
        hours = t / 4
        
        weekend_factor = 0.85 if date.weekday() >= 5 else 1.0
        
        base_pattern = (
            base_price +
            volatility * 0.5 * np.sin(2 * np.pi * (hours - 6) / 24) +
            volatility * 0.4 * np.exp(-((hours - 8) ** 2) / 4) +
            volatility * 0.7 * np.exp(-((hours - 19) ** 2) / 6) +
            -volatility * 0.3 * np.exp(-((hours - 13) ** 2) / 8)
        )
        
        noise = np.random.normal(0, volatility * 0.15, 96)
        prices = (base_pattern + noise) * weekend_factor
        prices = np.clip(prices, 15, 500)
        
        for i, price in enumerate(prices):
            timestamp = date + timedelta(minutes=i * 15)
            all_data.append({'timestamp': timestamp, 'price': price})
    
    df = pd.DataFrame(all_data)
    print(f"[OK] Generated {len(df)} prices ({df['price'].min():.0f}-{df['price'].max():.0f} EUR/MWh)")
    
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#                    UTILITAIRES
# ═══════════════════════════════════════════════════════════════════════════════

def to_numpy_96(df: pd.DataFrame, column: str = 'price') -> np.ndarray:
    """Convertit en array de 96 points."""
    
    if len(df) == 0:
        return np.array([])
    
    values = df[column].values
    n = len(values)
    
    if n == 96:
        return values
    elif n == 24:
        return np.repeat(values, 4)
    elif n == 48:
        return np.repeat(values, 2)
    elif n > 96:
        return values[:96]
    else:
        x_old = np.linspace(0, 1, n)
        x_new = np.linspace(0, 1, 96)
        return np.interp(x_new, x_old, values)


def fetch_day_ahead_prices(zone: str = 'DE_LU', n_days: int = 1) -> np.ndarray:
    """Fonction simple pour DA."""
    loader = PriceDataLoader()
    df = loader.load_prices(zone, n_days)
    return df['price'].values if len(df) > 0 else np.array([])


def fetch_historical_prices(zone: str = 'DE_LU', n_days: int = 7) -> pd.DataFrame:
    """Récupère historique DA."""
    loader = PriceDataLoader()
    return loader.load_prices(zone, n_days)


# ═══════════════════════════════════════════════════════════════════════════════
#                    TEST
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    
    print("\n" + "="*80)
    print("TEST: DONNÉES DAY-AHEAD + INTRADAY")
    print("="*80)
    
    loader = PriceDataLoader()
    
    # Test complet
    result = loader.load_all_prices('DE_LU', n_days=7)
    
    print("\n" + "="*80)
    print("RÉSULTAT FINAL")
    print("="*80)
    
    print(f"\n📊 Day-Ahead:")
    print(f"   Source: {result['source_da']}")
    print(f"   Points: {len(result['day_ahead'])}")
    if len(result['day_ahead']) > 0:
        print(f"   Range: {result['day_ahead']['price'].min():.2f} - {result['day_ahead']['price'].max():.2f} EUR/MWh")
    
    print(f"\n📈 Intraday:")
    print(f"   Source: {result['source_id']}")
    print(f"   Simulé: {'Oui' if result['is_id_simulated'] else 'Non (RÉEL!)'}")
    
    if isinstance(result['intraday'], pd.DataFrame):
        print(f"   Points: {len(result['intraday'])}")
        if len(result['intraday']) > 0:
            print(f"   Range: {result['intraday']['price'].min():.2f} - {result['intraday']['price'].max():.2f} EUR/MWh")
    else:
        print(f"   Points: {len(result['intraday']['mid'])}")
        print(f"   Range: {result['intraday']['mid'].min():.2f} - {result['intraday']['mid'].max():.2f} EUR/MWh")
    
    print("\n" + "="*80)