#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: app.py (Backend FastAPI)
# DESCRIPTION: Platform temps réel pour BESS Battery Trading
# ═══════════════════════════════════════════════════════════════════════════════

from fastapi import FastAPI, WebSocket, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List
import sys
import os

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.optimizer_advanced1 import BESSOptimizerMaxCycles

from common.price_forecaster_integration1 import load_price_forecaster
from tests.backtest_advanced import SimpleBacktester
from common.price_forecaster_lstm import load_price_forecaster
# ═══════════════════════════════════════════════════════════════════════════════
# FASTAPI SETUP
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(title="BESS Trading Platform", version="1.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════════════════════
# GLOBAL STATE
# ═══════════════════════════════════════════════════════════════════════════════

class BatteryState:
    def __init__(self):
        self.soc = 0.50  # 50% initial
        self.power = 0.0  # kW
        self.revenue = 0.0  # EUR
        self.timestamp = datetime.now()
        self.prices_da = None
        self.prices_forecast = None
        self.schedule = None
        self.soc_trajectory = []
        self.power_trajectory = []
        self.revenue_trajectory = []
        self.connected_clients = set()
        
    def to_dict(self):
        return {
            'soc': float(self.soc),
            'soc_percent': float(self.soc * 100),
            'power': float(self.power),
            'revenue': float(self.revenue),
            'timestamp': self.timestamp.isoformat(),
            'soc_trajectory': [float(x) for x in self.soc_trajectory[-96:]],
            'power_trajectory': [float(x) for x in self.power_trajectory[-96:]],
            'revenue_trajectory': [float(x) for x in self.revenue_trajectory[-96:]],
        }

battery_state = BatteryState()

# ═══════════════════════════════════════════════════════════════════════════════
# LOAD MODELS
# ═══════════════════════════════════════════════════════════════════════════════

print("[INIT] Loading models...")

# 1. Forecaster LSTM
forecaster = None
try:
    forecaster = load_price_forecaster()
    print("[OK] Forecaster loaded")
except Exception as e:
    print("[FATAL] Forecaster failed to load:")
    print(e)
    import traceback
    traceback.print_exc()
    forecaster = None

# 2. Optimizer
optimizer = None
try:
    from common.optimizer_advanced1 import BESSOptimizerMaxCycles
    optimizer = BESSOptimizerMaxCycles(capacity_kwh=900, max_power_kw=800)
    print("[OK] Optimizer loaded")
except Exception as e:
    print(f"[ERROR] Optimizer failed: {e}")
    import traceback
    traceback.print_exc()

# 3. Backtester (data)
bt = None
try:
    from tests.backtest_advanced import SimpleBacktester
    bt = SimpleBacktester(battery_capacity=900, battery_power=800)
    bt.load_real_data(zone='DE_LU', n_days=7)
    print("[OK] Backtester loaded")
except Exception as e:
    print(f"[ERROR] Backtester failed: {e}")
    import traceback
    traceback.print_exc()

print(f"[INIT] Status: forecaster={forecaster is not None}, optimizer={optimizer is not None}, bt={bt is not None}")

# ═══════════════════════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/")
async def get_dashboard():
    """Serve dashboard HTML"""
    return HTMLResponse(get_html())

@app.get("/api/status")
async def get_status():
    """Get current battery status"""
    return {
        "status": "online",
        "timestamp": datetime.now().isoformat(),
        "battery": battery_state.to_dict(),
        "models": {
            "forecaster": "ready" if forecaster else "not_loaded",
            "optimizer": "ready" if optimizer else "not_loaded",
            "data": "ready" if bt else "not_loaded"
        }
    }

@app.get("/api/data")
async def get_data():
    """Get current day data"""
    if bt is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    # Get today's data (first day of loaded data)
    prices_da = bt.prices_DA[:96].tolist()
    prices_id = bt.prices_ID[:96].tolist()
    
    return {
        "prices_da": prices_da,
        "prices_id": prices_id,
        "forecast": battery_state.prices_forecast.tolist() if battery_state.prices_forecast is not None else None,
        "schedule": battery_state.schedule.tolist() if battery_state.schedule is not None else None,
    }

@app.post("/api/optimize")
async def run_optimization():
    """Run optimization for today"""
    if forecaster is None or optimizer is None or bt is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        # Get today's prices
        prices_da = bt.prices_DA[:96]

        # Create DataFrame with TEMPORAL COLUMNS ✅
        df_hist = pd.DataFrame({
            'timestamp': pd.date_range(start='2026-01-20', periods=96, freq='15min'),
            'price': prices_da
        })

        # ✅ ADD TEMPORAL FEATURES!
        df_hist['hour'] = df_hist['timestamp'].dt.hour
        df_hist['day_of_week'] = df_hist['timestamp'].dt.dayofweek
        df_hist['day_of_year'] = df_hist['timestamp'].dt.dayofyear

        # Forecast
        print("[API] Running forecast...")
        prices_forecast = forecaster.get_forecast_da_24h(df_hist)
        battery_state.prices_forecast = prices_forecast

        # DEBUG LOGS
        print(f"[DEBUG] Forecast shape: {prices_forecast.shape}")
        print(f"[DEBUG] Forecast range: {prices_forecast.min():.2f} - {prices_forecast.max():.2f}")
        print(f"[DEBUG] Forecast first 10: {prices_forecast[:10]}")
        print(f"[DEBUG] Forecast values sent to frontend: {prices_forecast.tolist()[:10]}")
        
        # Optimize
        print("[API] Running optimizer...")

        forecast_result = forecaster.get_forecast_with_uncertainty(df_hist)

        result = optimizer.optimize(
            price_forecast=prices_forecast,  # ← pas 'forecast_result'
            soc_init=battery_state.soc,
            soc_final=None,
            aggressive=True
        )
                
        power_schedule = result['power']
        soc_schedule = result['soc'] / 900  # Convert to fraction
        revenue = result['revenue']
        
        battery_state.schedule = power_schedule
        battery_state.prices_da = prices_da
        
        # Initialize trajectory
        battery_state.soc_trajectory = soc_schedule.tolist()
        battery_state.power_trajectory = power_schedule.tolist()
        battery_state.revenue_trajectory = np.cumsum(power_schedule * prices_forecast * 0.25 / 1000).tolist()
        
        return {
            "status": "success",
            "forecast": prices_forecast.tolist(),
            "schedule": power_schedule.tolist(),
            "soc_trajectory": soc_schedule.tolist(),
            "revenue_total": float(revenue),
            "revenue_trajectory": battery_state.revenue_trajectory,
            "message": f"Optimization complete! Expected revenue: €{revenue:.2f}"
        }

    except Exception as e:
        print(f"[ERROR] Optimization failed: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/start")
async def start_simulation():
    """Start real-time simulation"""
    battery_state.soc = 0.50
    battery_state.power = 0.0
    battery_state.revenue = 0.0
    battery_state.timestamp = datetime.now()
    battery_state.soc_trajectory = [0.50]
    battery_state.power_trajectory = [0.0]
    battery_state.revenue_trajectory = [0.0]
    
    return {"status": "started", "soc": battery_state.soc}

@app.post("/api/reset")
async def reset():
    """Reset battery state"""
    battery_state.soc = 0.50
    battery_state.power = 0.0
    battery_state.revenue = 0.0
    battery_state.soc_trajectory = []
    battery_state.power_trajectory = []
    battery_state.revenue_trajectory = []
    
    return {"status": "reset"}

# ═══════════════════════════════════════════════════════════════════════════════
# WEBSOCKET FOR REAL-TIME UPDATES
# ═══════════════════════════════════════════════════════════════════════════════

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket for real-time data streaming"""
    await websocket.accept()
    battery_state.connected_clients.add(websocket)
    
    print(f"[WS] Client connected. Total: {len(battery_state.connected_clients)}")
    
    try:
        # Send initial state
        await websocket.send_json({
            "type": "initial_state",
            "data": battery_state.to_dict()
        })
        
        # Simulate real-time updates
        step = 0
        dt = 15 / 60  # 15 minutes in hours
        
        while True:
            # Receive command from client
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=1.0)
                command = json.loads(data)
                
                if command['type'] == 'step':
                    step = command.get('step', step)
                elif command['type'] == 'pause':
                    await websocket.send_json({"type": "paused"})
                    continue
                elif command['type'] == 'resume':
                    pass
                
            except asyncio.TimeoutError:
                pass
            
            # Simulate battery operation
            if battery_state.schedule is not None and step < len(battery_state.schedule):
                power = battery_state.schedule[step]
                price = battery_state.prices_da[step] if battery_state.prices_da is not None else 100
                forecast_price = battery_state.prices_forecast[step] if battery_state.prices_forecast is not None else 100
                
                # Update SoC
                energy_change = power * dt / (900 * 0.94)
                battery_state.soc = np.clip(battery_state.soc - energy_change, 0.20, 0.80)
                
                # Update revenue
                revenue_step = power * forecast_price * dt / 1000
                battery_state.revenue += revenue_step
                
                # Store trajectory
                battery_state.power = power
                battery_state.timestamp = datetime.now()
                battery_state.soc_trajectory.append(float(battery_state.soc))
                battery_state.power_trajectory.append(float(power))
                battery_state.revenue_trajectory.append(float(battery_state.revenue))
                
                # Send update
                await websocket.send_json({
                    "type": "update",
                    "step": step,
                    "data": {
                        "timestamp": battery_state.timestamp.isoformat(),
                        "soc": float(battery_state.soc),
                        "soc_percent": float(battery_state.soc * 100),
                        "power": float(power),
                        "price_da": float(price),
                        "price_forecast": float(forecast_price),
                        "revenue": float(battery_state.revenue),
                        "soc_trajectory": [float(x) for x in battery_state.soc_trajectory[-96:]],
                        "power_trajectory": [float(x) for x in battery_state.power_trajectory[-96:]],
                        "revenue_trajectory": [float(x) for x in battery_state.revenue_trajectory[-96:]],
                    }
                })
                
                step += 1
            
            # Sleep for visualization
            await asyncio.sleep(0.1)
    
    except Exception as e:
        print(f"[WS] Error: {e}")
    
    finally:
        battery_state.connected_clients.discard(websocket)
        print(f"[WS] Client disconnected. Total: {len(battery_state.connected_clients)}")

# ═══════════════════════════════════════════════════════════════════════════════
# HTML DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

def get_html():
    """Return dashboard HTML"""
    return '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>BESS Trading Platform - Real-Time Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        body {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #e2e8f0;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .card {
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 12px;
            padding: 20px;
            backdrop-filter: blur(10px);
        }
        .metric {
            text-align: center;
            padding: 20px;
        }
        .metric-value {
            font-size: 2.5rem;
            font-weight: bold;
            color: #60a5fa;
        }
        .metric-label {
            font-size: 0.9rem;
            color: #94a3b8;
            margin-top: 5px;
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
        .btn:active {
            transform: translateY(0);
        }
        .status-online {
            color: #10b981;
        }
        .status-offline {
            color: #ef4444;
        }
        .chart-container {
            position: relative;
            height: 300px;
            margin: 20px 0;
        }
        .progress-bar {
            background: linear-gradient(90deg, #0f172a, #3b82f6);
            border-radius: 8px;
            height: 30px;
            margin: 10px 0;
        }
        .progress-fill {
            height: 100%;
            border-radius: 8px;
            background: linear-gradient(90deg, #10b981, #3b82f6);
            transition: width 0.3s;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
            font-size: 0.9rem;
        }
    </style>
</head>
<body>
    <div class="min-h-screen p-8">
        <div class="max-w-7xl mx-auto">
            <!-- Header -->
            <div class="mb-8">
                <h1 class="text-4xl font-bold mb-2">⚡ BESS Trading Platform</h1>
                <p class="text-gray-400">Real-time Battery Energy Storage System Optimization</p>
                <p class="text-sm mt-2">
                    Status: <span id="status" class="status-online">🟢 Online</span>
                </p>
            </div>

            <!-- Control Panel -->
            <div class="card mb-8">
                <h2 class="text-xl font-bold mb-4">🎮 Control Panel</h2>
                <div class="flex gap-4 flex-wrap">
                    <button class="btn" onclick="runOptimization()">▶ Run Optimization</button>
                    <button class="btn" onclick="startSimulation()">▶ Start Simulation</button>
                    <button class="btn" onclick="togglePlayPause()" id="playPauseBtn">⏸ Pause</button>
                    <button class="btn" onclick="reset()" style="background: #ef4444;">🔄 Reset</button>
                </div>
            </div>

            <!-- Key Metrics -->
            <div class="grid grid-cols-2 md:grid-cols-4 gap-4 mb-8">
                <div class="card metric">
                    <div class="metric-value" id="socValue">50.0%</div>
                    <div class="metric-label">SoC (State of Charge)</div>
                </div>
                <div class="card metric">
                    <div class="metric-value" id="powerValue">0.0</div>
                    <div class="metric-label">Power (kW)</div>
                </div>
                <div class="card metric">
                    <div class="metric-value" id="revenueValue">€0.00</div>
                    <div class="metric-label">Revenue (EUR)</div>
                </div>
                <div class="card metric">
                    <div class="metric-value" id="timeValue">00:00</div>
                    <div class="metric-label">Time (HH:MM)</div>
                </div>
            </div>

            <!-- SoC Progress -->
            <div class="card mb-8">
                <h3 class="font-bold mb-4">📊 Battery State of Charge</h3>
                <div class="progress-bar">
                    <div class="progress-fill" id="socBar" style="width: 50%; border-radius: 8px; display: flex; align-items: center; justify-content: center; color: white; font-weight: bold;">50%</div>
                </div>
                <div class="text-sm text-gray-400 mt-2">20% (Min) ─── 50% (Current) ─── 80% (Max)</div>
            </div>

            <!-- Charts -->
            <div class="grid grid-cols-1 lg:grid-cols-2 gap-8 mb-8">
                <!-- SoC Chart -->
                <div class="card">
                    <h3 class="font-bold mb-4">📈 State of Charge Over Time</h3>
                    <div class="chart-container">
                        <canvas id="socChart"></canvas>
                    </div>
                </div>

                <!-- Power Chart -->
                <div class="card">
                    <h3 class="font-bold mb-4">⚡ Power Schedule</h3>
                    <div class="chart-container">
                        <canvas id="powerChart"></canvas>
                    </div>
                </div>

                <!-- Price Chart -->
                <div class="card">
                    <h3 class="font-bold mb-4">💰 Price Forecast vs Real</h3>
                    <div class="chart-container">
                        <canvas id="priceChart"></canvas>
                    </div>
                </div>

                <!-- Revenue Chart -->
                <div class="card">
                    <h3 class="font-bold mb-4">💵 Cumulative Revenue</h3>
                    <div class="chart-container">
                        <canvas id="revenueChart"></canvas>
                    </div>
                </div>
            </div>

            <!-- Data Table -->
            <div class="card">
                <h3 class="font-bold mb-4">📋 Hourly Breakdown</h3>
                <div class="overflow-x-auto">
                    <table class="w-full text-sm">
                        <thead class="border-b border-gray-600">
                            <tr>
                                <th class="text-left p-2">Hour</th>
                                <th class="text-right p-2">DA Price</th>
                                <th class="text-right p-2">Forecast</th>
                                <th class="text-right p-2">Power</th>
                                <th class="text-right p-2">SoC</th>
                                <th class="text-right p-2">Revenue</th>
                            </tr>
                        </thead>
                        <tbody id="dataTable">
                            <tr><td colspan="6" class="p-4 text-center">No data yet. Run optimization first.</td></tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>

    <script>
        let websocket = null;
        let charts = {};
        let isPlaying = false;
        let currentStep = 0;
        let simulationData = {
            prices_da: [],
            prices_forecast: [],
            schedule: [],
            soc_trajectory: [],
            power_trajectory: [],
            revenue_trajectory: []
        };

        // Initialize connection
        function initWebSocket() {
            websocket = new WebSocket(`ws://${window.location.host}/ws`);
            
            websocket.onmessage = function(event) {
                const message = JSON.parse(event.data);
                
                if (message.type === 'initial_state') {
                    updateUI(message.data);
                } else if (message.type === 'update') {
                    updateUI(message.data);
                    updateCharts(message.data);
                }
            };
            
            websocket.onerror = function() {
                document.getElementById('status').textContent = '🔴 Offline';
                document.getElementById('status').className = 'status-offline';
            };
            
            websocket.onopen = function() {
                document.getElementById('status').textContent = '🟢 Online';
                document.getElementById('status').className = 'status-online';
            };
        }

        // Update UI with data
        function updateUI(data) {
            document.getElementById('socValue').textContent = data.soc_percent.toFixed(1) + '%';
            document.getElementById('powerValue').textContent = data.power.toFixed(1) + ' kW';
            document.getElementById('revenueValue').textContent = '€' + data.revenue.toFixed(2);
            
            const time = new Date(data.timestamp);
            const hours = String(time.getHours()).padStart(2, '0');
            const minutes = String(time.getMinutes()).padStart(2, '0');
            document.getElementById('timeValue').textContent = hours + ':' + minutes;
            
            // Update progress bar
            const socPercent = data.soc_percent;
            document.getElementById('socBar').style.width = socPercent + '%';
            document.getElementById('socBar').textContent = socPercent.toFixed(1) + '%';
        }

        // Initialize charts
        function initCharts() {
            const chartOptions = {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        labels: { color: '#94a3b8' }
                    }
                },
                scales: {
                    y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148, 163, 184, 0.1)' } },
                    x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148, 163, 184, 0.1)' } }
                }
            };

            // SoC Chart
            charts.soc = new Chart(document.getElementById('socChart'), {
                type: 'line',
                data: { labels: [], datasets: [{ label: 'SoC (%)', data: [], borderColor: '#10b981', tension: 0.4, fill: true, backgroundColor: 'rgba(16, 185, 129, 0.1)' }] },
                options: chartOptions
            });

            // Power Chart
            charts.power = new Chart(document.getElementById('powerChart'), {
                type: 'bar',
                data: { labels: [], datasets: [{ label: 'Power (kW)', data: [], backgroundColor: '#3b82f6' }] },
                options: chartOptions
            });

            // Price Chart
            charts.price = new Chart(document.getElementById('priceChart'), {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [
                        { label: 'DA Price', data: [], borderColor: '#f59e0b', tension: 0.4 },
                        { label: 'Forecast', data: [], borderColor: '#8b5cf6', tension: 0.4, borderDash: [5, 5] }
                    ]
                },
                options: chartOptions
            });

            // Revenue Chart
            charts.revenue = new Chart(document.getElementById('revenueChart'), {
                type: 'line',
                data: { labels: [], datasets: [{ label: 'Revenue (EUR)', data: [], borderColor: '#06b6d4', tension: 0.4, fill: true, backgroundColor: 'rgba(6, 182, 212, 0.1)' }] },
                options: chartOptions
            });
        }

        // Update charts
        function updateCharts(data) {
            const step = currentStep;
            const hour = Math.floor(step / 4);
            const hourStr = String(hour).padStart(2, '0') + ':00';

            // Update data
            simulationData.soc_trajectory = data.soc_trajectory;
            simulationData.power_trajectory = data.power_trajectory;
            simulationData.revenue_trajectory = data.revenue_trajectory;

            // Update charts
            if (charts.soc) {
                const labels = Array.from({length: data.soc_trajectory.length}, (_, i) => (i * 15 / 60).toFixed(2) + 'h');
                charts.soc.data.labels = labels;
                charts.soc.data.datasets[0].data = data.soc_trajectory.map(x => x * 100);
                charts.soc.update('none');

                charts.power.data.labels = labels;
                charts.power.data.datasets[0].data = data.power_trajectory;
                charts.power.update('none');

                charts.revenue.data.labels = labels;
                charts.revenue.data.datasets[0].data = data.revenue_trajectory;
                charts.revenue.update('none');
            }

            // Update table
            updateTable(step);
        }

        // Update data table
        function updateTable(step) {
            // This will be populated when we have real data
        }

        // API Calls
        async function runOptimization() {
            try {
                const response = await fetch('/api/optimize', { method: 'POST' });
                const result = await response.json();
                
                if (response.ok) {
                    simulationData.prices_forecast = result.forecast;
                    simulationData.schedule = result.schedule;
                    simulationData.soc_trajectory = result.soc_trajectory;
                    simulationData.power_trajectory = result.power_trajectory;
                    simulationData.revenue_trajectory = result.revenue_trajectory;
                    
                    // Get DA prices from API
                    const dataResponse = await fetch('/api/data');
                    const dataResult = await dataResponse.json();
                    
                    if (charts.price) {
                        const labels = Array.from({length: result.forecast.length}, (_, i) => {
                            const hour = Math.floor(i / 4);
                            return String(hour).padStart(2, '0') + ':00';
                        });
                        
                        charts.price.data.labels = labels;
                        charts.price.data.datasets[0].data = dataResult.prices_da || Array(result.forecast.length).fill(100);
                        charts.price.data.datasets[1].data = result.forecast;
                        charts.price.update();
                        
                        // Update other charts
                        if (charts.soc) {
                            const socLabels = Array.from({length: result.soc_trajectory.length}, (_, i) => (i * 15 / 60).toFixed(2) + 'h');
                            charts.soc.data.labels = socLabels;
                            charts.soc.data.datasets[0].data = result.soc_trajectory.map(x => x * 100);
                            charts.soc.update('none');

                            charts.power.data.labels = socLabels;
                            charts.power.data.datasets[0].data = result.power_trajectory;
                            charts.power.update('none');

                            charts.revenue.data.labels = socLabels;
                            charts.revenue.data.datasets[0].data = result.revenue_trajectory;
                            charts.revenue.update('none');
                        }
                    }
                    
                    alert('✅ Optimization complete!\\n' + result.message);
                }
            } catch (error) {
                alert('❌ Error: ' + error);
            }
        }

        async function startSimulation() {
            await fetch('/api/start', { method: 'POST' });
            currentStep = 0;
            isPlaying = true;
            document.getElementById('playPauseBtn').textContent = '⏸ Pause';
            
            // Start sending step commands
            if (websocket) {
                const stepInterval = setInterval(() => {
                    if (isPlaying && currentStep < 96) {
                        websocket.send(JSON.stringify({ type: 'step', step: currentStep }));
                        currentStep++;
                    } else if (currentStep >= 96) {
                        clearInterval(stepInterval);
                    }
                }, 100);
            }
        }

        function togglePlayPause() {
            isPlaying = !isPlaying;
            const btn = document.getElementById('playPauseBtn');
            btn.textContent = isPlaying ? '⏸ Pause' : '▶ Resume';
            
            if (isPlaying) {
                startSimulation();
            }
        }

        async function reset() {
            await fetch('/api/reset', { method: 'POST' });
            currentStep = 0;
            isPlaying = false;
            simulationData = {
                prices_da: [],
                prices_forecast: [],
                schedule: [],
                soc_trajectory: [],
                power_trajectory: [],
                revenue_trajectory: []
            };
            
            // Clear charts
            Object.values(charts).forEach(chart => {
                chart.data.labels = [];
                chart.data.datasets.forEach(ds => ds.data = []);
                chart.update();
            });
        }

        // Initialize on load
        window.addEventListener('load', () => {
            initCharts();
            initWebSocket();
        });
    </script>
</body>
</html>
'''

if __name__ == "__main__":
    print("\n" + "="*80)
    print("🚀 BESS Trading Platform - Starting on http://localhost:8000")
    print("="*80 + "\n")
    
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)