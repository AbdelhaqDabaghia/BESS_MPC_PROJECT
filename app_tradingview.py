#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: app_tradingview.py
# DESCRIPTION: Dashboard interactif style TradingView pour analyse BESS
#              Avec zones colorées pour charge/discharge
# ═══════════════════════════════════════════════════════════════════════════════

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional

app = FastAPI(title="BESS TradingView Platform", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════

historical_data = None

def load_data():
    global historical_data
    # CHEMIN VERS LE FICHIER CASADI
    csv_path = r"C:\Users\dabag\OneDrive\Documents\MPC_RL\BESS_MPC_PROJECT\battery_schedule_realistic.csv"
    
    try:
        print(f"[INIT] Loading data from {csv_path}...")
        df = pd.read_csv(csv_path)
        df['datetime'] = pd.to_datetime(df['datetime'])
        df['timestamp'] = df['datetime'].astype(np.int64) // 10**9  # Unix timestamp
        df = df.sort_values('datetime')
        historical_data = df
        print(f"[OK] Loaded {len(df)} records from {df['datetime'].min()} to {df['datetime'].max()}")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to load data: {e}")
        return False

load_data()

# ═══════════════════════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/")
async def get_dashboard():
    return HTMLResponse(get_html())

@app.get("/api/data/full")
async def get_full_data(
    start: Optional[str] = None,
    end: Optional[str] = None,
    limit: Optional[int] = 10000
):
    """Get full dataset with optional date filtering"""
    print(f"[API] /api/data/full called with limit={limit}")
    
    if historical_data is None:
        print("[ERROR] Historical data is None!")
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    print(f"[API] Historical data has {len(historical_data)} rows")
    df = historical_data.copy()
    
    # Apply date filters
    if start:
        df = df[df['datetime'] >= pd.to_datetime(start)]
    if end:
        df = df[df['datetime'] <= pd.to_datetime(end)]
    
    print(f"[API] After filtering: {len(df)} rows")
    
    # Limit for performance
    if len(df) > limit:
        step = len(df) // limit
        df = df.iloc[::step]
        print(f"[API] Sampled down to: {len(df)} rows (step={step})")
    
    print(f"[API] Preparing data for {len(df)} records...")
    
    # Prepare data for Lightweight Charts
    price_data = []
    power_data = []
    soc_data = []
    markers = []
    charge_zones = []
    discharge_zones = []
    
    for idx, row in df.iterrows():
        timestamp = int(row['timestamp'])
        price = float(row['price'])
        power = float(row['power_kw'])
        
        # Price as line
        price_data.append({
            'time': timestamp,
            'value': price
        })
        
        # Power as histogram
        power_data.append({
            'time': timestamp,
            'value': power,
            'color': '#10b981' if power > 0 else ('#ef4444' if power < 0 else '#6b7280')
        })
        
        # SoC as line
        soc_data.append({
            'time': timestamp,
            'value': float(row['soc'] * 100)
        })
        
        # Zones colorées pour charge/discharge
        if power > 10:  # Charge (power_kw > 0 = charge dans ta convention)
            charge_zones.append({
                'time': timestamp,
                'value': price
            })
        elif power < -10:  # Discharge (power_kw < 0 = discharge)
            discharge_zones.append({
                'time': timestamp,
                'value': price
            })
        
        # Add markers for significant charge/discharge events
        if abs(power) > 700:
            markers.append({
                'time': timestamp,
                'position': 'aboveBar' if power > 0 else 'belowBar',
                'color': '#10b981' if power > 0 else '#ef4444',
                'shape': 'arrowUp' if power > 0 else 'arrowDown',
                'text': f"{'CHG' if power > 0 else 'DCH'} {abs(power):.0f}kW"
            })
    
    print(f"[API] Prepared {len(price_data)} price points, {len(charge_zones)} charge zones, {len(discharge_zones)} discharge zones")
    
    result = {
        "price_data": price_data,
        "power_data": power_data,
        "soc_data": soc_data,
        "markers": markers,
        "charge_zones": charge_zones,
        "discharge_zones": discharge_zones,
        "date_range": {
            "start": str(df['datetime'].min()),
            "end": str(df['datetime'].max())
        },
        "total_records": len(df)
    }
    
    print(f"[API] Returning data successfully")
    return result

@app.get("/api/data/day")
async def get_day_data(date: str):
    """Get detailed data for a specific day"""
    if historical_data is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    target_date = pd.to_datetime(date).date()
    df = historical_data[historical_data['datetime'].dt.date == target_date].copy()
    
    if len(df) == 0:
        raise HTTPException(status_code=404, detail=f"No data found for {date}")
    
    # Prepare detailed day view
    operations = []
    for idx, row in df.iterrows():
        operations.append({
            'datetime': row['datetime'].isoformat(),
            'hour': int(row['hour']),
            'minute': int(row['minute']),
            'price': float(row['price']),
            'power_kw': float(row['power_kw']),
            'soc': float(row['soc']),
            'action': row['action'],
            'energy_kwh': float(row['energy_kwh'])
        })
    
    # Calculate day statistics (convention: power_kw > 0 = charge = buying)
    revenue = -(df['price'] * df['power_kw'] * 0.25 / 1000).sum()
    energy_charged = df[df['power_kw'] > 0]['power_kw'].sum() * 0.25
    energy_discharged = abs(df[df['power_kw'] < 0]['power_kw'].sum() * 0.25)
    
    return {
        "date": date,
        "operations": operations,
        "statistics": {
            "revenue": float(revenue),
            "energy_charged": float(energy_charged),
            "energy_discharged": float(energy_discharged),
            "avg_price": float(df['price'].mean()),
            "min_price": float(df['price'].min()),
            "max_price": float(df['price'].max()),
            "price_volatility": float(df['price'].std())
        }
    }

@app.get("/api/data/month")
async def get_month_data(year: int, month: int):
    """Get all daily operations for a specific month"""
    if historical_data is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    df = historical_data.copy()
    df['year'] = df['datetime'].dt.year
    df['month'] = df['datetime'].dt.month
    
    month_data = df[(df['year'] == year) & (df['month'] == month)]
    
    if len(month_data) == 0:
        raise HTTPException(status_code=404, detail=f"No data for {year}-{month}")
    
    # Group by day
    daily_operations = []
    for date in month_data['datetime'].dt.date.unique():
        day_data = month_data[month_data['datetime'].dt.date == date]
        
        revenue = -(day_data['price'] * day_data['power_kw'] * 0.25 / 1000).sum()
        
        daily_operations.append({
            'date': str(date),
            'revenue': float(revenue),
            'avg_price': float(day_data['price'].mean()),
            'operations_count': len(day_data),
            'charge_count': len(day_data[day_data['action'] == 'charge']),
            'discharge_count': len(day_data[day_data['action'] == 'discharge']),
            'energy_traded': float(abs(day_data['power_kw']).sum() * 0.25)
        })
    
    return {
        "year": year,
        "month": month,
        "daily_operations": daily_operations,
        "month_summary": {
            "total_revenue": float(sum(d['revenue'] for d in daily_operations)),
            "avg_daily_revenue": float(np.mean([d['revenue'] for d in daily_operations])),
            "best_day": max(daily_operations, key=lambda x: x['revenue']),
            "worst_day": min(daily_operations, key=lambda x: x['revenue'])
        }
    }

# ═══════════════════════════════════════════════════════════════════════════════
# HTML DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

def get_html():
    return '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>BESS TradingView Dashboard</title>
    <script src="https://unpkg.com/lightweight-charts@4.1.0/dist/lightweight-charts.standalone.production.js"></script>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        body {
            background: #0f172a;
            color: #e2e8f0;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 0;
        }
        .container {
            max-width: 100%;
            margin: 0 auto;
            padding: 20px;
        }
        .card {
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
        }
        #chart {
            width: 100%;
            height: 600px;
            background: #1e293b;
            border-radius: 8px;
        }
        .control-panel {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            margin-bottom: 20px;
        }
        .btn {
            background: #3b82f6;
            color: white;
            padding: 10px 20px;
            border-radius: 8px;
            border: none;
            cursor: pointer;
            font-weight: 500;
            transition: all 0.3s;
        }
        .btn:hover {
            background: #2563eb;
            transform: translateY(-2px);
        }
        .btn-secondary {
            background: #6366f1;
        }
        .btn-success {
            background: #10b981;
        }
        .btn-danger {
            background: #ef4444;
        }
        select, input {
            background: #1e293b;
            color: #e2e8f0;
            padding: 10px;
            border-radius: 8px;
            border: 1px solid rgba(148, 163, 184, 0.2);
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-top: 20px;
        }
        .stat-card {
            background: rgba(59, 130, 246, 0.1);
            padding: 15px;
            border-radius: 8px;
            text-align: center;
        }
        .stat-value {
            font-size: 1.8rem;
            font-weight: bold;
            color: #60a5fa;
        }
        .stat-label {
            font-size: 0.85rem;
            color: #94a3b8;
            margin-top: 5px;
        }
        .operations-table {
            width: 100%;
            margin-top: 20px;
            border-collapse: collapse;
        }
        .operations-table th,
        .operations-table td {
            padding: 10px;
            text-align: left;
            border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        }
        .operations-table th {
            background: rgba(59, 130, 246, 0.2);
            font-weight: 600;
        }
        .charge {
            color: #10b981;
        }
        .discharge {
            color: #ef4444;
        }
        .loading {
            text-align: center;
            padding: 40px;
            color: #94a3b8;
        }
        .legend {
            display: flex;
            gap: 20px;
            margin-top: 10px;
            flex-wrap: wrap;
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .legend-color {
            width: 20px;
            height: 20px;
            border-radius: 4px;
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <div class="card">
            <h1 class="text-3xl font-bold mb-2">⚡ BESS TradingView Dashboard</h1>
            <p class="text-gray-400">Interactive 4-Year Battery Trading Analysis with Charge/Discharge Zones</p>
            
            <!-- Légende -->
            <div class="legend">
                <div class="legend-item">
                    <div class="legend-color" style="background: rgba(16, 185, 129, 0.5);"></div>
                    <span>🟢 Charge Zone (Buying)</span>
                </div>
                <div class="legend-item">
                    <div class="legend-color" style="background: rgba(239, 68, 68, 0.5);"></div>
                    <span>🔴 Discharge Zone (Selling)</span>
                </div>
                <div class="legend-item">
                    <div class="legend-color" style="background: #f59e0b;"></div>
                    <span>🟡 Price (€/MWh)</span>
                </div>
                <div class="legend-item">
                    <div class="legend-color" style="background: #10b981;"></div>
                    <span>🟢 SoC (%)</span>
                </div>
            </div>
        </div>

        <!-- Control Panel -->
        <div class="card">
            <h2 class="text-xl font-bold mb-4">🎮 Navigation & Controls</h2>
            <div class="control-panel">
                <button class="btn" onclick="loadFullData()">📊 Load All Data</button>
                <button class="btn btn-secondary" onclick="zoomToMonth()">📅 Zoom to Month</button>
                <button class="btn btn-success" onclick="fitContent()">🔍 Fit Content</button>
                <button class="btn btn-danger" onclick="resetZoom()">🔄 Reset Zoom</button>
                
                <select id="monthSelect" onchange="onMonthChange()">
                    <option value="">Select Month...</option>
                </select>
                
                <input type="date" id="daySelect" onchange="onDayChange()" />
            </div>
            <div class="text-sm text-gray-400 mt-2">
                💡 Use mouse wheel to zoom, drag to pan. Green zones = charging (buying low), Red zones = discharging (selling high)
            </div>
        </div>

        <!-- Chart Container -->
        <div class="card">
            <h2 class="text-xl font-bold mb-4">📈 Price & Power Analysis with Charge/Discharge Zones</h2>
            <div id="chart"></div>
        </div>

        <!-- Statistics -->
        <div class="card">
            <h2 class="text-xl font-bold mb-4">📊 Current View Statistics</h2>
            <div class="stats-grid" id="statsGrid">
                <div class="stat-card">
                    <div class="stat-value" id="totalRevenue">-</div>
                    <div class="stat-label">Total Revenue (€)</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="avgPrice">-</div>
                    <div class="stat-label">Avg Price (€/MWh)</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="totalRecords">-</div>
                    <div class="stat-label">Data Points</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="dateRange">-</div>
                    <div class="stat-label">Date Range</div>
                </div>
                <div class="stat-card" style="background: rgba(16, 185, 129, 0.2);">
                    <div class="stat-value charge" id="chargeCount">-</div>
                    <div class="stat-label">Charge Events</div>
                </div>
                <div class="stat-card" style="background: rgba(239, 68, 68, 0.2);">
                    <div class="stat-value discharge" id="dischargeCount">-</div>
                    <div class="stat-label">Discharge Events</div>
                </div>
            </div>
        </div>

        <!-- Day Details -->
        <div class="card" id="dayDetails" style="display: none;">
            <h2 class="text-xl font-bold mb-4">📅 Day Details: <span id="selectedDate"></span></h2>
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-value" id="dayRevenue">-</div>
                    <div class="stat-label">Revenue</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value charge" id="dayEnergyCharged">-</div>
                    <div class="stat-label">Energy Charged (kWh)</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value discharge" id="dayEnergyDischarged">-</div>
                    <div class="stat-label">Energy Discharged (kWh)</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="dayPriceRange">-</div>
                    <div class="stat-label">Price Range (€/MWh)</div>
                </div>
            </div>
            
            <h3 class="text-lg font-bold mt-6 mb-2">⚡ Operations</h3>
            <div style="max-height: 400px; overflow-y: auto;">
                <table class="operations-table">
                    <thead>
                        <tr>
                            <th>Time</th>
                            <th>Price (€/MWh)</th>
                            <th>Power (kW)</th>
                            <th>Action</th>
                            <th>SoC (%)</th>
                            <th>Energy (kWh)</th>
                        </tr>
                    </thead>
                    <tbody id="operationsTable">
                    </tbody>
                </table>
            </div>
        </div>

        <!-- Month Details -->
        <div class="card" id="monthDetails" style="display: none;">
            <h2 class="text-xl font-bold mb-4">📅 Month Details: <span id="selectedMonth"></span></h2>
            <div class="stats-grid">
                <div class="stat-card">
                    <div class="stat-value" id="monthRevenue">-</div>
                    <div class="stat-label">Total Revenue</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="monthAvgRevenue">-</div>
                    <div class="stat-label">Avg Daily Revenue</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="monthBestDay">-</div>
                    <div class="stat-label">Best Day</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="monthWorstDay">-</div>
                    <div class="stat-label">Worst Day</div>
                </div>
            </div>
            
            <h3 class="text-lg font-bold mt-6 mb-2">📊 Daily Operations</h3>
            <div style="max-height: 400px; overflow-y: auto;">
                <table class="operations-table">
                    <thead>
                        <tr>
                            <th>Date</th>
                            <th>Revenue (€)</th>
                            <th>Avg Price (€/MWh)</th>
                            <th>Charge Count</th>
                            <th>Discharge Count</th>
                            <th>Energy Traded (kWh)</th>
                        </tr>
                    </thead>
                    <tbody id="monthTable">
                    </tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        // =================================================================
        // GLOBAL VARIABLES
        // =================================================================
        var chart = null;
        var priceSeries = null;
        var powerSeries = null;
        var socSeries = null;
        var chargeAreaSeries = null;
        var dischargeAreaSeries = null;
        var currentData = null;
        var availableMonths = [];

        // =================================================================
        // INITIALIZE CHART
        // =================================================================
        function initializeChart() {
            const chartContainer = document.getElementById('chart');
            
            chart = LightweightCharts.createChart(chartContainer, {
                width: chartContainer.clientWidth,
                height: 600,
                layout: {
                    background: { color: '#1e293b' },
                    textColor: '#94a3b8',
                },
                grid: {
                    vertLines: { color: 'rgba(148, 163, 184, 0.1)' },
                    horzLines: { color: 'rgba(148, 163, 184, 0.1)' },
                },
                crosshair: {
                    mode: LightweightCharts.CrosshairMode.Normal,
                },
                rightPriceScale: {
                    borderColor: 'rgba(148, 163, 184, 0.2)',
                },
                timeScale: {
                    borderColor: 'rgba(148, 163, 184, 0.2)',
                    timeVisible: true,
                    secondsVisible: false,
                },
            });

            // Zone de charge (vert) - DOIT ÊTRE AJOUTÉ EN PREMIER pour être en arrière-plan
            chargeAreaSeries = chart.addAreaSeries({
                topColor: 'rgba(16, 185, 129, 0.4)',
                bottomColor: 'rgba(16, 185, 129, 0.05)',
                lineColor: 'rgba(16, 185, 129, 0.8)',
                lineWidth: 0,
                crosshairMarkerVisible: false,
            });

            // Zone de discharge (rouge)
            dischargeAreaSeries = chart.addAreaSeries({
                topColor: 'rgba(239, 68, 68, 0.4)',
                bottomColor: 'rgba(239, 68, 68, 0.05)',
                lineColor: 'rgba(239, 68, 68, 0.8)',
                lineWidth: 0,
                crosshairMarkerVisible: false,
            });

            // Prix (ligne jaune) - par-dessus les zones
            priceSeries = chart.addLineSeries({
                color: '#f59e0b',
                lineWidth: 2,
                title: 'Price (€/MWh)',
            });

            // Power histogram
            powerSeries = chart.addHistogramSeries({
                priceFormat: { type: 'volume' },
                priceScaleId: 'power',
                title: 'Power (kW)',
            });

            // SoC line
            socSeries = chart.addLineSeries({
                color: '#10b981',
                lineWidth: 2,
                priceScaleId: 'soc',
                title: 'SoC (%)',
            });

            chart.priceScale('power').applyOptions({
                scaleMargins: { top: 0.7, bottom: 0 },
            });

            chart.priceScale('soc').applyOptions({
                scaleMargins: { top: 0, bottom: 0.7 },
            });

            window.addEventListener('resize', function() {
                chart.applyOptions({ width: chartContainer.clientWidth });
            });
            
            console.log('[INIT] Chart initialized with charge/discharge zones');
        }

        // =================================================================
        // LOAD DATA
        // =================================================================
        async function loadFullData() {
            console.log('[DEBUG] loadFullData() called');
            try {
                const chartContainer = document.getElementById('chart');
                const loading = document.createElement('div');
                loading.className = 'loading';
                loading.id = 'loadingDiv';
                loading.innerHTML = '⏳ Loading 4 years of data with charge/discharge zones...';
                chartContainer.appendChild(loading);

                console.log('[DEBUG] Fetching data from API...');
                const response = await fetch('/api/data/full?limit=20000');
                console.log('[DEBUG] Response status:', response.status);
                
                if (!response.ok) {
                    throw new Error('API returned status ' + response.status);
                }
                
                const data = await response.json();
                console.log('[DEBUG] Data received:', {
                    price_data_length: data.price_data.length,
                    charge_zones_length: data.charge_zones.length,
                    discharge_zones_length: data.discharge_zones.length
                });
                
                currentData = data;

                // Charger les zones AVANT les autres données
                console.log('[DEBUG] Setting charge zones...');
                if (data.charge_zones && data.charge_zones.length > 0) {
                    chargeAreaSeries.setData(data.charge_zones);
                }
                
                console.log('[DEBUG] Setting discharge zones...');
                if (data.discharge_zones && data.discharge_zones.length > 0) {
                    dischargeAreaSeries.setData(data.discharge_zones);
                }

                console.log('[DEBUG] Setting price data...');
                priceSeries.setData(data.price_data);
                
                console.log('[DEBUG] Setting power data...');
                powerSeries.setData(data.power_data);
                
                console.log('[DEBUG] Setting SOC data...');
                socSeries.setData(data.soc_data);
                
                console.log('[DEBUG] Setting markers...');
                priceSeries.setMarkers(data.markers);

                // Update statistics
                document.getElementById('totalRecords').textContent = data.total_records.toLocaleString();
                document.getElementById('dateRange').textContent = 
                    new Date(data.date_range.start).toLocaleDateString() + ' - ' + 
                    new Date(data.date_range.end).toLocaleDateString();

                const avgPrice = data.price_data.reduce((sum, d) => sum + d.value, 0) / data.price_data.length;
                document.getElementById('avgPrice').textContent = avgPrice.toFixed(2);
                
                document.getElementById('chargeCount').textContent = data.charge_zones.length.toLocaleString();
                document.getElementById('dischargeCount').textContent = data.discharge_zones.length.toLocaleString();

                console.log('[DEBUG] Fitting content...');
                chart.timeScale().fitContent();
                
                console.log('[DEBUG] Populating month selector...');
                populateMonthSelector(data.date_range.start, data.date_range.end);

                document.getElementById('loadingDiv').remove();
                console.log('[DEBUG] Data loaded successfully!');
                alert('✅ Data loaded!\\n\\n🟢 Green zones = Charging (buying at low price)\\n🔴 Red zones = Discharging (selling at high price)\\n\\nUse mouse wheel to zoom, drag to pan.');

            } catch (error) {
                console.error('[ERROR] Failed to load data:', error);
                alert('❌ Error: ' + error.message);
                const loadingDiv = document.getElementById('loadingDiv');
                if (loadingDiv) loadingDiv.remove();
            }
        }

        function populateMonthSelector(startDate, endDate) {
            const select = document.getElementById('monthSelect');
            select.innerHTML = '<option value="">Select Month...</option>';
            
            const start = new Date(startDate);
            const end = new Date(endDate);
            
            let current = new Date(start.getFullYear(), start.getMonth(), 1);
            availableMonths = [];
            
            while (current <= end) {
                const year = current.getFullYear();
                const month = current.getMonth() + 1;
                const label = current.toLocaleDateString('en-US', { year: 'numeric', month: 'long' });
                
                availableMonths.push({ year: year, month: month, label: label });
                
                const option = document.createElement('option');
                option.value = year + '-' + month;
                option.textContent = label;
                select.appendChild(option);
                
                current.setMonth(current.getMonth() + 1);
            }
        }

        function zoomToMonth() {
            const select = document.getElementById('monthSelect');
            if (!select.value) {
                alert('Please select a month first!');
                return;
            }
            
            const parts = select.value.split('-');
            const year = parseInt(parts[0]);
            const month = parseInt(parts[1]);
            const startDate = new Date(year, month - 1, 1);
            const endDate = new Date(year, month, 0);
            
            chart.timeScale().setVisibleRange({
                from: startDate.getTime() / 1000,
                to: endDate.getTime() / 1000,
            });
        }

        async function onMonthChange() {
            const select = document.getElementById('monthSelect');
            if (!select.value) return;
            
            const parts = select.value.split('-');
            const year = parseInt(parts[0]);
            const month = parseInt(parts[1]);
            
            try {
                const response = await fetch('/api/data/month?year=' + year + '&month=' + month);
                const data = await response.json();
                
                displayMonthDetails(data);
                zoomToMonth();
                
            } catch (error) {
                alert('❌ Error: ' + error);
            }
        }

        function displayMonthDetails(data) {
            document.getElementById('monthDetails').style.display = 'block';
            document.getElementById('dayDetails').style.display = 'none';
            document.getElementById('selectedMonth').textContent = data.year + '-' + String(data.month).padStart(2, '0');
            
            document.getElementById('monthRevenue').textContent = '€' + data.month_summary.total_revenue.toFixed(2);
            document.getElementById('monthAvgRevenue').textContent = '€' + data.month_summary.avg_daily_revenue.toFixed(2);
            document.getElementById('monthBestDay').textContent = 
                data.month_summary.best_day.date + ' (€' + data.month_summary.best_day.revenue.toFixed(2) + ')';
            document.getElementById('monthWorstDay').textContent = 
                data.month_summary.worst_day.date + ' (€' + data.month_summary.worst_day.revenue.toFixed(2) + ')';
            
            const tbody = document.getElementById('monthTable');
            tbody.innerHTML = '';
            
            data.daily_operations.forEach(function(day) {
                const row = tbody.insertRow();
                const dateCell = row.insertCell();
                const revenueCell = row.insertCell();
                const priceCell = row.insertCell();
                const chargeCell = row.insertCell();
                const dischargeCell = row.insertCell();
                const energyCell = row.insertCell();
                
                const link = document.createElement('a');
                link.href = '#';
                link.className = 'text-blue-400 hover:underline';
                link.textContent = day.date;
                link.onclick = function() { loadDay(day.date); return false; };
                dateCell.appendChild(link);
                
                revenueCell.className = day.revenue > 0 ? 'text-green-400' : 'text-red-400';
                revenueCell.textContent = '€' + day.revenue.toFixed(2);
                priceCell.textContent = '€' + day.avg_price.toFixed(2);
                chargeCell.className = 'charge';
                chargeCell.textContent = day.charge_count;
                dischargeCell.className = 'discharge';
                dischargeCell.textContent = day.discharge_count;
                energyCell.textContent = day.energy_traded.toFixed(2);
            });
            
            tbody.parentElement.scrollTop = 0;
        }

        async function onDayChange() {
            const input = document.getElementById('daySelect');
            if (!input.value) return;
            loadDay(input.value);
        }

        async function loadDay(date) {
            try {
                const response = await fetch('/api/data/day?date=' + date);
                const data = await response.json();
                
                displayDayDetails(data);
                
                const dayStart = new Date(date);
                const dayEnd = new Date(date);
                dayEnd.setDate(dayEnd.getDate() + 1);
                
                chart.timeScale().setVisibleRange({
                    from: dayStart.getTime() / 1000,
                    to: dayEnd.getTime() / 1000,
                });
                
            } catch (error) {
                alert('❌ No data for this date');
            }
        }

        function displayDayDetails(data) {
            document.getElementById('dayDetails').style.display = 'block';
            document.getElementById('monthDetails').style.display = 'none';
            document.getElementById('selectedDate').textContent = data.date;
            
            const stats = data.statistics;
            const revenueEl = document.getElementById('dayRevenue');
            revenueEl.textContent = '€' + stats.revenue.toFixed(2);
            revenueEl.className = 'stat-value ' + (stats.revenue > 0 ? 'charge' : 'discharge');
            
            document.getElementById('dayEnergyCharged').textContent = stats.energy_charged.toFixed(2);
            document.getElementById('dayEnergyDischarged').textContent = stats.energy_discharged.toFixed(2);
            document.getElementById('dayPriceRange').textContent = 
                stats.min_price.toFixed(2) + ' - ' + stats.max_price.toFixed(2);
            
            const tbody = document.getElementById('operationsTable');
            tbody.innerHTML = '';
            
            data.operations.forEach(function(op) {
                const row = tbody.insertRow();
                const time = new Date(op.datetime).toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' });
                const actionClass = op.action === 'charge' ? 'charge' : (op.action === 'discharge' ? 'discharge' : '');
                
                row.insertCell().textContent = time;
                row.insertCell().textContent = '€' + op.price.toFixed(2);
                
                const powerCell = row.insertCell();
                powerCell.className = actionClass;
                powerCell.textContent = op.power_kw.toFixed(1);
                
                const actionCell = row.insertCell();
                actionCell.className = actionClass;
                actionCell.textContent = op.action.toUpperCase();
                
                row.insertCell().textContent = (op.soc * 100).toFixed(1) + '%';
                row.insertCell().textContent = op.energy_kwh.toFixed(1);
            });
            
            tbody.parentElement.scrollTop = 0;
        }

        function fitContent() {
            chart.timeScale().fitContent();
        }

        function resetZoom() {
            chart.timeScale().resetTimeScale();
        }

        window.addEventListener('load', function() {
            console.log('[INIT] Initializing...');
            initializeChart();
            loadFullData();
        });
    </script>
</body>
</html>
'''

if __name__ == "__main__":
    print("\n" + "="*80)
    print("🚀 BESS TradingView Dashboard v2.0 - http://localhost:8000")
    print("   With Charge/Discharge Zones Visualization")
    print("="*80 + "\n")
    
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)