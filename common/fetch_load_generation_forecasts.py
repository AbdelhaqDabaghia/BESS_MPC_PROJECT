#!/usr/bin/env python3
"""
fetch_load_generation_forecasts.py

Télécharge depuis ENTSO-E:
- Forecasted Load (demande prévue)
- Forecasted Wind Generation (onshore + offshore)
- Forecasted Solar Generation

Et combine avec les prix existants pour créer un dataset ML enrichi.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from entsoe import EntsoePandasClient
import warnings
warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

# Votre clé API
API_KEY = "5840226a-f8fa-456d-acbb-6b77f164b86e"

# Zone (Allemagne-Luxembourg)
ZONE = "10Y1001A1001A82H"  # DE-LU
ZONE_DE = "10Y1001A1001A83F"  # Allemagne seule (pour génération)

# Période
START_DATE = "2021-10-01"
END_DATE = "2026-01-29"

# Fichiers
PRICES_FILE = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_da_4years_hybrid.csv"
OUTPUT_FILE = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\common\prices_with_forecasts_ML.csv"

# ═══════════════════════════════════════════════════════════════════════════════
# FONCTIONS DE TÉLÉCHARGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_load_forecast(client, start, end, zone):
    """
    Télécharge les prévisions de charge (demande électrique).
    
    Args:
        client: EntsoePandasClient
        start: pd.Timestamp avec timezone
        end: pd.Timestamp avec timezone
        zone: str
    
    Returns:
        pd.Series avec index datetime
    """
    print(f"\n[LOAD FORECAST] Téléchargement: {start.date()} → {end.date()}")
    
    try:
        # Day-ahead total load forecast
        load = client.query_load_forecast(zone, start=start, end=end)
        print(f"   ✓ Téléchargé {len(load)} points de charge prévue")
        return load
    except Exception as e:
        print(f"   ❌ Erreur: {e}")
        return None


def fetch_wind_solar_forecast(client, start, end, zone):
    """
    Télécharge les prévisions de production éolienne et solaire.
    
    Args:
        client: EntsoePandasClient
        start: pd.Timestamp avec timezone
        end: pd.Timestamp avec timezone
        zone: str
    
    Returns:
        dict avec 'wind_onshore', 'wind_offshore', 'solar'
    """
    print(f"\n[WIND/SOLAR FORECAST] Téléchargement: {start.date()} → {end.date()}")
    
    try:
        # Day-ahead generation forecast par type
        gen_forecast = client.query_wind_and_solar_forecast(zone, start=start, end=end)
        
        # gen_forecast est un DataFrame avec colonnes pour chaque type
        result = {}
        
        if isinstance(gen_forecast, pd.DataFrame):
            # Colonnes possibles selon la zone
            if 'Wind Onshore' in gen_forecast.columns:
                result['wind_onshore'] = gen_forecast['Wind Onshore']
                print(f"   ✓ Wind Onshore: {len(result['wind_onshore'])} points")
            
            if 'Wind Offshore' in gen_forecast.columns:
                result['wind_offshore'] = gen_forecast['Wind Offshore']
                print(f"   ✓ Wind Offshore: {len(result['wind_offshore'])} points")
            
            if 'Solar' in gen_forecast.columns:
                result['solar'] = gen_forecast['Solar']
                print(f"   ✓ Solar: {len(result['solar'])} points")
            
            # Parfois les colonnes ont des noms différents
            for col in gen_forecast.columns:
                if 'wind' in col.lower() and 'onshore' in col.lower():
                    result['wind_onshore'] = gen_forecast[col]
                elif 'wind' in col.lower() and 'offshore' in col.lower():
                    result['wind_offshore'] = gen_forecast[col]
                elif 'solar' in col.lower() or 'pv' in col.lower():
                    result['solar'] = gen_forecast[col]
        
        if not result:
            print("   ⚠️  Aucune donnée de génération trouvée, colonnes:", gen_forecast.columns.tolist() if isinstance(gen_forecast, pd.DataFrame) else "N/A")
        
        return result if result else None
        
    except Exception as e:
        print(f"   ❌ Erreur: {e}")
        return None


def download_forecasts_chunked(api_key, zone, start_date, end_date, chunk_days=90):
    """
    Télécharge toutes les prévisions par tranches pour éviter timeouts.
    
    Args:
        api_key: str
        zone: str
        start_date: str 'YYYY-MM-DD'
        end_date: str 'YYYY-MM-DD'
        chunk_days: int (jours par tranche)
    
    Returns:
        pd.DataFrame avec toutes les prévisions
    """
    print("="*80)
    print("TÉLÉCHARGEMENT DES PRÉVISIONS LOAD/WIND/SOLAR")
    print("="*80)
    
    # Convertir dates avec timezone
    start = pd.to_datetime(start_date).tz_localize('Europe/Brussels')
    end = pd.to_datetime(end_date).tz_localize('Europe/Brussels')
    
    print(f"\n📅 Période totale: {start.date()} → {end.date()}")
    print(f"📍 Zone: {zone}")
    print(f"📊 Stratégie: Téléchargement par tranches de {chunk_days} jours")
    
    client = EntsoePandasClient(api_key=api_key)
    
    # Stocker tous les résultats
    all_load = []
    all_wind_onshore = []
    all_wind_offshore = []
    all_solar = []
    
    # Télécharger par tranches
    current = start
    chunk_num = 1
    
    while current < end:
        chunk_end = min(current + pd.Timedelta(days=chunk_days), end)
        
        print(f"\n{'='*80}")
        print(f"TRANCHE {chunk_num}: {current.date()} → {chunk_end.date()}")
        print(f"{'='*80}")
        
        # Load forecast
        load = fetch_load_forecast(client, current, chunk_end, zone)
        if load is not None:
            all_load.append(load)
        
        # Wind & Solar forecast
        gen = fetch_wind_solar_forecast(client, current, chunk_end, ZONE_DE)
        if gen is not None:
            if 'wind_onshore' in gen:
                all_wind_onshore.append(gen['wind_onshore'])
            if 'wind_offshore' in gen:
                all_wind_offshore.append(gen['wind_offshore'])
            if 'solar' in gen:
                all_solar.append(gen['solar'])
        
        current = chunk_end + pd.Timedelta(hours=1)
        chunk_num += 1
        
        # Petit délai pour éviter rate limiting
        import time
        time.sleep(1)
    
    # Combiner toutes les tranches
    print(f"\n{'='*80}")
    print("COMBINAISON DES TRANCHES")
    print(f"{'='*80}")
    
    results = {}
    
    if all_load:
        load_combined = pd.concat(all_load).sort_index()
        load_combined = load_combined[~load_combined.index.duplicated(keep='first')]
        # Aplatir si nécessaire
        if hasattr(load_combined, 'values'):
            load_vals = load_combined.values
            if len(load_vals.shape) > 1:
                load_vals = load_vals.flatten()
            results['load_forecast'] = pd.Series(load_vals, index=load_combined.index)
        else:
            results['load_forecast'] = load_combined
        print(f"✓ Load Forecast: {len(load_combined):,} points")
    
    if all_wind_onshore:
        wind_on = pd.concat(all_wind_onshore).sort_index()
        wind_on = wind_on[~wind_on.index.duplicated(keep='first')]
        # Aplatir si nécessaire
        if hasattr(wind_on, 'values'):
            wind_vals = wind_on.values
            if len(wind_vals.shape) > 1:
                wind_vals = wind_vals.flatten()
            results['wind_onshore_forecast'] = pd.Series(wind_vals, index=wind_on.index)
        else:
            results['wind_onshore_forecast'] = wind_on
        print(f"✓ Wind Onshore: {len(wind_on):,} points")
    
    if all_wind_offshore:
        wind_off = pd.concat(all_wind_offshore).sort_index()
        wind_off = wind_off[~wind_off.index.duplicated(keep='first')]
        # Aplatir si nécessaire
        if hasattr(wind_off, 'values'):
            wind_off_vals = wind_off.values
            if len(wind_off_vals.shape) > 1:
                wind_off_vals = wind_off_vals.flatten()
            results['wind_offshore_forecast'] = pd.Series(wind_off_vals, index=wind_off.index)
        else:
            results['wind_offshore_forecast'] = wind_off
        print(f"✓ Wind Offshore: {len(wind_off):,} points")
    
    if all_solar:
        solar_combined = pd.concat(all_solar).sort_index()
        solar_combined = solar_combined[~solar_combined.index.duplicated(keep='first')]
        # Aplatir si nécessaire
        if hasattr(solar_combined, 'values'):
            solar_vals = solar_combined.values
            if len(solar_vals.shape) > 1:
                solar_vals = solar_vals.flatten()
            results['solar_forecast'] = pd.Series(solar_vals, index=solar_combined.index)
        else:
            results['solar_forecast'] = solar_combined
        print(f"✓ Solar: {len(solar_combined):,} points")
    
    if not results:
        raise Exception("❌ Aucune donnée téléchargée!")
    
    # Créer DataFrame
    df = pd.DataFrame(results)
    
    # Enlever timezone pour faciliter merge
    df.index = df.index.tz_localize(None)
    df = df.reset_index()
    df.rename(columns={'index': 'datetime'}, inplace=True)
    
    return df


def merge_with_prices(forecasts_df, prices_file):
    """
    Combine les prévisions avec les prix existants.
    
    Args:
        forecasts_df: pd.DataFrame avec prévisions
        prices_file: str (chemin vers CSV prix)
    
    Returns:
        pd.DataFrame combiné
    """
    print(f"\n{'='*80}")
    print("FUSION AVEC LES PRIX")
    print(f"{'='*80}")
    
    # Charger prix
    print(f"\n[1/3] Chargement des prix: {prices_file}")
    prices = pd.read_csv(prices_file)
    prices['datetime'] = pd.to_datetime(prices['datetime'])
    print(f"   ✓ {len(prices):,} prix chargés")
    
    # Merger
    print(f"\n[2/3] Fusion des datasets...")
    merged = pd.merge(
        prices,
        forecasts_df,
        on='datetime',
        how='left'  # Garder tous les prix même si prévisions manquantes
    )
    
    print(f"   ✓ Dataset combiné: {len(merged):,} lignes")
    
    # Statistiques des données manquantes
    print(f"\n[3/3] Analyse des données manquantes:")
    for col in forecasts_df.columns:
        if col != 'datetime':
            missing = merged[col].isna().sum()
            pct = (missing / len(merged)) * 100
            print(f"   {col}: {missing:,} manquantes ({pct:.1f}%)")
    
    return merged


def interpolate_missing(df):
    """
    Interpole les valeurs manquantes.
    """
    print(f"\n{'='*80}")
    print("INTERPOLATION DES VALEURS MANQUANTES")
    print(f"{'='*80}")
    
    forecast_cols = [col for col in df.columns if 'forecast' in col]
    
    for col in forecast_cols:
        before = df[col].isna().sum()
        if before > 0:
            df[col] = df[col].interpolate(method='linear', limit_direction='both')
            after = df[col].isna().sum()
            filled = before - after
            print(f"   {col}: {filled:,} valeurs interpolées")
    
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    
    print("\n" + "="*80)
    print("ENRICHISSEMENT DU DATASET AVEC PRÉVISIONS")
    print("="*80)
    print(f"\nAPI Key: ✓ Configurée")
    print(f"Période: {START_DATE} → {END_DATE}")
    print(f"Fichier prix: {PRICES_FILE}")
    print(f"Sortie: {OUTPUT_FILE}")
    
    print(f"\n📋 Données à télécharger:")
    print(f"   ✓ Load Forecast (demande électrique prévue)")
    print(f"   ✓ Wind Onshore Forecast (éolien terrestre)")
    print(f"   ✓ Wind Offshore Forecast (éolien offshore)")
    print(f"   ✓ Solar Forecast (photovoltaïque)")
    
    input("\n⏸️  Appuyez sur ENTRÉE pour démarrer (peut prendre 20-40 min)...")
    
    try:
        print("\n🚀 DÉMARRAGE...\n")
        
        # 1. Télécharger prévisions
        forecasts = download_forecasts_chunked(
            api_key=API_KEY,
            zone=ZONE,
            start_date=START_DATE,
            end_date=END_DATE,
            chunk_days=90  # 3 mois par tranche
        )
        
        # 2. Fusionner avec prix
        merged = merge_with_prices(forecasts, PRICES_FILE)
        
        # 3. Interpoler valeurs manquantes
        merged = interpolate_missing(merged)
        
        # 4. Sauvegarder
        print(f"\n{'='*80}")
        print("SAUVEGARDE")
        print(f"{'='*80}")
        
        merged.to_csv(OUTPUT_FILE, index=False)
        
        import os
        size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
        print(f"\n💾 Fichier créé: {OUTPUT_FILE}")
        print(f"   Taille: {size_mb:.2f} MB")
        print(f"   Lignes: {len(merged):,}")
        print(f"   Colonnes: {len(merged.columns)}")
        
        # 5. Afficher échantillon
        print(f"\n📋 COLONNES DISPONIBLES:")
        for i, col in enumerate(merged.columns, 1):
            print(f"   {i}. {col}")
        
        print(f"\n📊 ÉCHANTILLON (10 premières lignes):")
        print(merged.head(10).to_string(index=False))
        
        # 6. Statistiques
        print(f"\n{'='*80}")
        print("STATISTIQUES FINALES")
        print(f"{'='*80}")
        
        print(f"\n💰 Prix:")
        print(f"   Moyen: {merged['price'].mean():.2f} EUR/MWh")
        print(f"   Min: {merged['price'].min():.2f} EUR/MWh")
        print(f"   Max: {merged['price'].max():.2f} EUR/MWh")
        
        if 'load_forecast' in merged.columns:
            print(f"\n⚡ Demande (Load):")
            print(f"   Moyenne: {merged['load_forecast'].mean():.0f} MW")
            print(f"   Min: {merged['load_forecast'].min():.0f} MW")
            print(f"   Max: {merged['load_forecast'].max():.0f} MW")
        
        if 'wind_onshore_forecast' in merged.columns:
            print(f"\n🌬️  Éolien Onshore:")
            print(f"   Moyenne: {merged['wind_onshore_forecast'].mean():.0f} MW")
            print(f"   Max: {merged['wind_onshore_forecast'].max():.0f} MW")
        
        if 'solar_forecast' in merged.columns:
            print(f"\n☀️  Solaire:")
            print(f"   Moyenne: {merged['solar_forecast'].mean():.0f} MW")
            print(f"   Max: {merged['solar_forecast'].max():.0f} MW")
        
        print("\n" + "="*80)
        print("✅ SUCCÈS! DATASET ENRICHI CRÉÉ")
        print("="*80)
        print(f"\n👉 Utilisez {OUTPUT_FILE} pour entraîner votre modèle ML!")
        print(f"   Features disponibles: Prix + Load + Wind + Solar")
        
    except Exception as e:
        print("\n" + "="*80)
        print("❌ ERREUR")
        print("="*80)
        print(f"\n{e}\n")
        
        import traceback
        traceback.print_exc()
        
        print("\n💡 Conseils:")
        print("   • Le téléchargement peut prendre 20-40 minutes")
        print("   • En cas d'échec, relancez (les données déjà téléchargées ne seront pas perdues)")
        print("   • Vérifiez votre connexion internet")