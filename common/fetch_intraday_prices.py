"""
=============================================================================
 fetch_intraday_prices.py
 
 Fetch prix INTRADAY réels depuis ENTSO-E et/ou Energy-Charts
 Sauvegarde en CSV: timestamp, price_intraday
 
 Usage:
   python fetch_intraday_prices.py --token TON_TOKEN_ENTSOE \
                                   --zone DE_LU \
                                   --start 2022-01-01 \
                                   --end 2025-07-31
=============================================================================
"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
import argparse
import time
import xml.etree.ElementTree as ET


# ═══════════════════════════════════════════════════════════════════════════════
# 1. ENTSO-E CLIENT
# ═══════════════════════════════════════════════════════════════════════════════

ENTSOE_ZONES = {
    'DE_LU': '10Y1001A1001A82H',  # DE-LU (Germany-Luxembourg)
    'DE': '10Y1001A1001A83F',
    'LU': '10Y1001A1001A82H',
    'FR': '10YFR-RTE------C',
    'BE': '10YBE----------2',
    'NL': '10YNL----------L',
    'AT': '10YAT-APG------L',
    'CH': '10YCH-SWISSGRIDZ',
}


def fetch_entsoe_intraday(token, zone='DE_LU', start='2022-01-01', end='2025-07-31'):
    """
    Fetch prix intraday depuis ENTSO-E Transparency Platform.
    
    ENTSO-E fournit les prix intraday via:
      - Document A44 processType=A51 : Intraday (Continuous, ID)
      
    Note: ENTSO-E ne fournit pas toujours les prix intraday continus.
    Ce qui est disponible dépend de la zone.
    """
    
    area_code = ENTSOE_ZONES.get(zone.upper(), '10Y1001A1001A82H')
    base_url = "https://web-api.tp.entsoe.eu/api"
    
    start_dt = datetime.strptime(start, '%Y-%m-%d')
    end_dt = datetime.strptime(end, '%Y-%m-%d')
    
    all_data = []
    
    # ENTSO-E limite à ~1 an par requête, on fait par mois
    current = start_dt
    total_months = (end_dt.year - start_dt.year) * 12 + (end_dt.month - start_dt.month) + 1
    month_count = 0
    
    print(f"\n[ENTSO-E] Fetching Intraday prices for {zone} ({area_code})")
    print(f"          Period: {start} → {end} (~{total_months} mois)")
    
    while current < end_dt:
        month_end = min(current + timedelta(days=31), end_dt)
        # Arrondir au premier du mois suivant
        if month_end.day > 1:
            month_end = month_end.replace(day=1)
            if month_end <= current:
                month_end = end_dt
        
        period_start = current.strftime('%Y%m%d') + '0000'
        period_end = month_end.strftime('%Y%m%d') + '0000'
        
        month_count += 1
        
        # ─── Essayer Day-Ahead d'abord (A44 / A01) ───
        # Puis Intraday (A44 / A51 pour continuous)
        
        for process_type, label in [('A51', 'Intraday'), ('A01', 'Day-Ahead')]:
            params = {
                'securityToken': token,
                'documentType': 'A44',
                'processType': process_type,
                'in_Domain': area_code,
                'out_Domain': area_code,
                'periodStart': period_start,
                'periodEnd': period_end,
            }
            
            try:
                response = requests.get(base_url, params=params, timeout=60)
                
                if response.status_code == 200 and '<' in response.text[:10]:
                    prices = parse_entsoe_xml(response.text)
                    if len(prices) > 0:
                        all_data.append(prices)
                        if month_count <= 2 or month_count % 6 == 0:
                            print(f"  [{month_count}/{total_months}] "
                                  f"{current.strftime('%Y-%m')} → "
                                  f"{len(prices)} prix ({label})")
                        break
                elif response.status_code == 401:
                    print(f"  [ERROR] Token invalide!")
                    return pd.DataFrame()
                elif response.status_code == 429:
                    print(f"  [WAIT] Rate limited, attente 60s...")
                    time.sleep(60)
                    continue
                    
            except Exception as e:
                if month_count <= 3:
                    print(f"  [ERROR] {current.strftime('%Y-%m')}: {e}")
            
            time.sleep(0.5)  # Rate limiting
        
        current = month_end
    
    if all_data:
        df = pd.concat(all_data, ignore_index=True)
        df = df.drop_duplicates(subset='timestamp').sort_values('timestamp').reset_index(drop=True)
        print(f"\n[ENTSO-E] Total: {len(df):,} prix")
        return df
    
    print("[ENTSO-E] Aucune donnée récupérée")
    return pd.DataFrame()


def parse_entsoe_xml(xml_text):
    """Parse la réponse XML ENTSO-E en DataFrame."""
    
    rows = []
    
    try:
        root = ET.fromstring(xml_text)
        ns = {'ns': 'urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3'}
        
        # Chercher aussi sans namespace
        if not root.findall('.//ns:TimeSeries', ns):
            # Essayer d'extraire le namespace du root
            tag = root.tag
            if '{' in tag:
                ns_uri = tag.split('{')[1].split('}')[0]
                ns = {'ns': ns_uri}
        
        for ts in root.findall('.//ns:TimeSeries', ns):
            for period in ts.findall('.//ns:Period', ns):
                # Résolution
                resolution_elem = period.find('.//ns:resolution', ns)
                resolution = resolution_elem.text if resolution_elem is not None else 'PT60M'
                
                if 'PT15M' in resolution:
                    step_minutes = 15
                elif 'PT30M' in resolution:
                    step_minutes = 30
                else:
                    step_minutes = 60
                
                # Start time
                start_elem = period.find('.//ns:start', ns)
                if start_elem is None:
                    continue
                start_text = start_elem.text
                
                # Parse start time
                try:
                    start_time = datetime.fromisoformat(start_text.replace('Z', '+00:00'))
                except:
                    try:
                        start_time = datetime.strptime(start_text[:19], '%Y-%m-%dT%H:%M:%S')
                    except:
                        continue
                
                # Points
                for point in period.findall('.//ns:Point', ns):
                    pos_elem = point.find('ns:position', ns)
                    price_elem = point.find('ns:price.amount', ns)
                    
                    if pos_elem is not None and price_elem is not None:
                        try:
                            position = int(pos_elem.text)
                            price = float(price_elem.text)
                            
                            ts_time = start_time + timedelta(minutes=(position - 1) * step_minutes)
                            
                            rows.append({
                                'timestamp': ts_time.replace(tzinfo=None),
                                'price_intraday': price,
                            })
                        except (ValueError, TypeError):
                            continue
    
    except ET.ParseError as e:
        print(f"  [XML ERROR] {e}")
    
    if rows:
        return pd.DataFrame(rows)
    return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
# 2. ENERGY-CHARTS CLIENT (fallback gratuit)
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_energy_charts_intraday(zone='DE_LU', start='2022-01-01', end='2025-07-31'):
    """
    Fetch prix intraday depuis Energy-Charts (Fraunhofer ISE).
    GRATUIT, pas de token.
    """
    
    EC_ZONES = {
        'DE_LU': 'DE-LU', 'DE': 'DE-LU', 'LU': 'DE-LU',
        'FR': 'FR', 'AT': 'AT', 'BE': 'BE', 'NL': 'NL',
    }
    
    ec_zone = EC_ZONES.get(zone.upper(), 'DE-LU')
    base_url = "https://api.energy-charts.info/price"
    
    start_dt = datetime.strptime(start, '%Y-%m-%d')
    end_dt = datetime.strptime(end, '%Y-%m-%d')
    
    all_data = []
    current = start_dt
    
    print(f"\n[Energy-Charts] Fetching prices for {ec_zone}...")
    print(f"                Period: {start} → {end}")
    
    # Energy-Charts: requête par année
    while current < end_dt:
        year_end = min(datetime(current.year + 1, 1, 1), end_dt)
        
        params = {
            'bzn': ec_zone,
            'start': current.strftime('%Y-%m-%d'),
            'end': year_end.strftime('%Y-%m-%d'),
        }
        
        try:
            response = requests.get(base_url, params=params, timeout=60)
            
            if response.status_code == 200:
                data = response.json()
                
                print(f"  [{current.year}] Fields: {list(data.keys())}")
                
                timestamps = data.get('unix_seconds', [])
                
                if not timestamps:
                    current = year_end
                    continue
                
                # Chercher les prix intraday et day-ahead
                da_prices = data.get('price', [None] * len(timestamps))
                
                id_prices = None
                id_key = None
                for key in ['price_intraday', 'intraday_continuous', 'intraday_vwap',
                            'intraday', 'id3_price', 'id1_price']:
                    if key in data and data[key] is not None:
                        if any(v is not None for v in data[key]):
                            id_prices = data[key]
                            id_key = key
                            break
                
                # Construire le DataFrame
                rows = []
                for i, unix_ts in enumerate(timestamps):
                    ts = datetime.utcfromtimestamp(unix_ts)
                    
                    row = {'timestamp': ts}
                    
                    if da_prices and i < len(da_prices) and da_prices[i] is not None:
                        row['price_da'] = da_prices[i]
                    
                    if id_prices and i < len(id_prices) and id_prices[i] is not None:
                        row['price_intraday'] = id_prices[i]
                    
                    rows.append(row)
                
                df = pd.DataFrame(rows)
                all_data.append(df)
                
                n_id = df['price_intraday'].notna().sum() if 'price_intraday' in df.columns else 0
                n_da = df['price_da'].notna().sum() if 'price_da' in df.columns else 0
                print(f"          DA: {n_da:,} | ID: {n_id:,} prices "
                      f"(key: {id_key})")
        
        except Exception as e:
            print(f"  [ERROR] {current.year}: {e}")
        
        current = year_end
        time.sleep(1)
    
    if all_data:
        df = pd.concat(all_data, ignore_index=True)
        df = df.drop_duplicates(subset='timestamp').sort_values('timestamp').reset_index(drop=True)
        print(f"\n[Energy-Charts] Total: {len(df):,} lignes")
        return df
    
    return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
# 3. MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Fetch Intraday Prices')
    parser.add_argument('--token', type=str, default=None,
                        help='ENTSO-E Security Token')
    parser.add_argument('--zone', type=str, default='DE_LU')
    parser.add_argument('--start', type=str, default='2022-01-01')
    parser.add_argument('--end', type=str, default='2025-07-31')
    parser.add_argument('--output', type=str, default='intraday_prices.csv')
    args = parser.parse_args()
    
    print("=" * 65)
    print("  FETCH INTRADAY PRICES")
    print(f"  Zone: {args.zone} | {args.start} → {args.end}")
    print("=" * 65)
    
    df_final = pd.DataFrame()
    
    # ─── Source 1: ENTSO-E (si token fourni) ───
    if args.token:
        print(f"\n{'─'*40}")
        print("  Source 1: ENTSO-E")
        print(f"{'─'*40}")
        
        df_entsoe = fetch_entsoe_intraday(
            token=args.token,
            zone=args.zone,
            start=args.start,
            end=args.end,
        )
        
        if len(df_entsoe) > 0:
            df_final = df_entsoe
            print(f"  ✓ ENTSO-E: {len(df_entsoe):,} prix intraday")
    
    # ─── Source 2: Energy-Charts (gratuit, fallback) ───
    print(f"\n{'─'*40}")
    print("  Source 2: Energy-Charts (gratuit)")
    print(f"{'─'*40}")
    
    df_ec = fetch_energy_charts_intraday(
        zone=args.zone,
        start=args.start,
        end=args.end,
    )
    
    if len(df_ec) > 0:
        if len(df_final) == 0:
            df_final = df_ec
        else:
            # Merge: prendre ENTSO-E en priorité, Energy-Charts en complément
            if 'price_intraday' in df_ec.columns:
                df_ec = df_ec.rename(columns={'price_intraday': 'price_id_ec'})
                df_final = df_final.merge(df_ec[['timestamp', 'price_id_ec']],
                                          on='timestamp', how='outer')
                # Remplir les trous ENTSO-E avec Energy-Charts
                if 'price_intraday' in df_final.columns:
                    df_final['price_intraday'] = df_final['price_intraday'].fillna(
                        df_final.get('price_id_ec'))
                df_final = df_final.drop(columns=['price_id_ec'], errors='ignore')
    
    # ─── Nettoyer et sauvegarder ───
    if len(df_final) == 0:
        print("\n  ⚠️ Aucune donnée récupérée!")
        return
    
    # S'assurer que timestamp est clean
    df_final['timestamp'] = pd.to_datetime(df_final['timestamp'])
    df_final = df_final.sort_values('timestamp').reset_index(drop=True)
    df_final = df_final.drop_duplicates(subset='timestamp')
    
    # Garder les colonnes essentielles
    cols_to_keep = ['timestamp']
    if 'price_intraday' in df_final.columns:
        cols_to_keep.append('price_intraday')
    if 'price_da' in df_final.columns:
        cols_to_keep.append('price_da')
    
    df_final = df_final[cols_to_keep].reset_index(drop=True)
    
    # Stats
    print(f"\n{'='*65}")
    print(f"  RÉSULTAT")
    print(f"{'='*65}")
    print(f"  Lignes  : {len(df_final):,}")
    print(f"  Période : {df_final['timestamp'].min()} → {df_final['timestamp'].max()}")
    print(f"  Colonnes: {df_final.columns.tolist()}")
    
    if 'price_intraday' in df_final.columns:
        valid = df_final['price_intraday'].notna()
        print(f"  Prix ID : {valid.sum():,} valides ({valid.mean():.1%})")
        print(f"  Range   : [{df_final['price_intraday'].min():.2f}, "
              f"{df_final['price_intraday'].max():.2f}] €/MWh")
    
    if 'price_da' in df_final.columns:
        valid = df_final['price_da'].notna()
        print(f"  Prix DA : {valid.sum():,} valides ({valid.mean():.1%})")
    
    # Sauvegarder
    df_final.to_csv(args.output, index=False)
    print(f"\n  ✅ Sauvegardé: {args.output}")
    print(f"     {len(df_final):,} lignes")
    
    # Aperçu
    print(f"\n  Aperçu:")
    print(df_final.head(10).to_string(index=False))


if __name__ == '__main__':
    main()