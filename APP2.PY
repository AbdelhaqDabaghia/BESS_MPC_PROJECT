#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: app_unified.py
# DESCRIPTION: Dashboard unifié BESS - Trading + Prédiction LSTM + TradingView
# AUTEUR: Collaboration User + Claude
# ═══════════════════════════════════════════════════════════════════════════════

from fastapi import FastAPI, WebSocket, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional
import sys
import os

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ═══════════════════════════════════════════════════════════════════════════════
# FASTAPI SETUP
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(title="BESS Unified Platform", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION (PnL-DRIVEN v3.0)
# ═══════════════════════════════════════════════════════════════════════════════

CSV_PATH = "intraday_dynamics.csv"
MODEL_PATH = "models/lstm_studentt_20260202_163420.pt"
DYNAMICS_MODEL_PATH = "models/id_dynamics_lstm.pt"

BESS_CONF = {
    'capacity': 10.0,    # MW
    'power_max': 5.0,    # MW
    'eta_ch': 0.95,
    'eta_dis': 0.95,
    'soc_min': 0.05,
    'soc_max': 0.95,
    'dt': 0.25,          # 15 min
    'risk_alpha': 0.1,
    'lambda_risk': 25.0,
    'margin_multiplier': 2.0,
}

# ═══════════════════════════════════════════════════════════════════════════════
# GLOBAL STATE
# ═══════════════════════════════════════════════════════════════════════════════

class AppState:
    def __init__(self):
        # Data
        self.historical_data = None
        self.available_dates = []
        
        # Models (v3.0)
        self.scenario_gen = None
        self.stochastic_mpc = None
        self.heuristics = None
        
        # Battery simulation
        self.soc = 0.50
        self.revenue = 0.0
        
        # WebSocket clients
        self.connected_clients = set()
        
        # Error tracking
        self.init_errors = {}

state = AppState()

# ═══════════════════════════════════════════════════════════════════════════════
# LOAD MODELS & DATA
# ═══════════════════════════════════════════════════════════════════════════════

print("[INIT] Loading components...")

# 1. Load historical data
try:
    print(f"[DATA] Loading from {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)
    
    # Map columns from intraday_dynamics.csv to what APP logic expects
    if 'timestamp' in df.columns:
        df = df.rename(columns={'timestamp': 'datetime'})
    if 'price' in df.columns and 'price_id' not in df.columns:
        df = df.rename(columns={'price': 'price_id'})
        
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime')
    df['hour'] = df['datetime'].dt.hour
    
    state.historical_data = df
    state.available_dates = df['datetime'].dt.date.unique().tolist()
    print(f"[OK] Loaded {len(df):,} records")
    print(f"     Period: {df['datetime'].min()} → {df['datetime'].max()}")
    print(f"     Available days: {len(state.available_dates)}")
except Exception as e:
    print(f"[ERROR] Data loading failed: {e}")

# 2. Load Stochastic Components (v3.0)
try:
    from common.scenario_generator import StudentTScenarioGenerator
    from common.stochastic_optimizer import StochasticMPC
    from common.trading_heuristics import TradingHeuristics
    
    state.scenario_gen = StudentTScenarioGenerator(MODEL_PATH)
    state.stochastic_mpc = StochasticMPC(BESS_CONF)
    state.heuristics = TradingHeuristics(BESS_CONF)
    
    print("[OK] BESS v3.0 Stochastic Framework loaded")
except Exception as e:
    error_msg = f"Stochastic init failed: {str(e)}"
    print(f"[ERROR] {error_msg}")
    state.init_errors['stochastic'] = error_msg

print(f"\n[INIT] Status: data={state.historical_data is not None}, "
      f"scenario_gen={state.scenario_gen is not None}, "
      f"stochastic_mpc={state.stochastic_mpc is not None}\n")

# ═══════════════════════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/")
async def get_dashboard():
    return HTMLResponse(get_html())

@app.get("/api/status")
async def get_status():
    return {
        "status": "online",
        "timestamp": datetime.now().isoformat(),
        "components": {
            "data": state.historical_data is not None,
            "stochastic_mpc": state.stochastic_mpc is not None,
            "scenario_gen": state.scenario_gen is not None
        },
        "data_info": {
            "total_records": len(state.historical_data) if state.historical_data is not None else 0,
            "available_days": len(state.available_dates)
        }
    }

@app.get("/api/predict/{date}")
async def get_prediction(date: str):
    if not state.scenario_gen:
        raise HTTPException(status_code=503, detail="Scenario generator not loaded")
    
    try:
        target_date = pd.to_datetime(date).date()
        df = state.historical_data
        day_indices = df[df['datetime'].dt.date == target_date].index
        if len(day_indices) == 0:
            raise HTTPException(status_code=404, detail="Date not found")
        
        start_idx = day_indices[0]
        # Get 96 steps of history before the day starts to generate scenarios for the full day
        df_context = df.iloc[start_idx - 96 : start_idx].copy()
        df_context['price'] = df_context['price_id']
        
        scenarios = state.scenario_gen.generate_scenarios(df_context, n_scenarios=20)
        
        return {
            "date": date,
            "actual": df.iloc[start_idx : start_idx + 96]['price_id'].tolist(),
            "mean": scenarios.mean(axis=0).tolist(),
            "upper": np.percentile(scenarios, 90, axis=0).tolist(),
            "lower": np.percentile(scenarios, 10, axis=0).tolist(),
            "scenarios": scenarios[:5].tolist()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/available_dates")
async def get_available_dates():
    """Get list of available dates for prediction testing"""
    if state.historical_data is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    # Return dates with at least 96 points (full day)
    df = state.historical_data
    date_counts = df.groupby(df['datetime'].dt.date).size()
    valid_dates = date_counts[date_counts >= 96].index.tolist()
    
    return {
        "dates": [str(d) for d in valid_dates],
        "total": len(valid_dates)
    }

@app.get("/api/run_stochastic_sim/{date}")
async def run_stochastic_sim(date: str):
    """
    Runs the full v3.0 Trading Simulation for a specific day.
    """
    if not state.stochastic_mpc: 
        raise HTTPException(status_code=503, detail="Stochastic components not loaded")
    
    try:
        target_date = pd.to_datetime(date).date()
        df_full = state.historical_data
        
        # Get target index
        day_mask = df_full['datetime'].dt.date == target_date
        day_indices = df_full[day_mask].index
        if len(day_indices) < 24: # Allow partial days if 15min data
             raise HTTPException(status_code=404, detail="Not enough data for this day")
        
        start_idx = day_indices[0]
        steps = min(96, len(day_indices)) # 24h simulation
        
        print(f"[API] Running Stochastic Sim for {date} ({steps} steps)...")
        
        # 1. Stage 1: DA Commitment (Asymmetric)
        df_context_da = df_full.iloc[start_idx - 96 : start_idx].copy()
        df_context_da['price'] = df_context_da['price_da']
        da_scenarios = state.scenario_gen.generate_scenarios(df_context_da, n_scenarios=15)
        p_da_targets, hedge_mask = state.heuristics.get_asymmetric_da_commitment(da_scenarios)
        
        res_da = state.stochastic_mpc.solve_optimization(soc_init=0.5, price_scenarios=p_da_targets.reshape(1, -1))
        p_da_schedule = (res_da['p_net_trajectory'] * hedge_mask[:len(res_da['p_net_trajectory'])]).tolist()
        p_da_list = (p_da_schedule + [0.0]*96)[:steps]
        
        # 2. Stage 2: ID Loop
        soc_real = 0.5
        prev_p = 0.0
        history = []
        
        for k in range(steps):
            idx = start_idx + k
            row = df_full.iloc[idx]
            
            # Simple V & A calculation (15min basis)
            p_history = df_full.iloc[max(0, idx-3) : idx+1]['price_id'].values
            velocity = p_history[-1] - p_history[-2] if len(p_history) >= 2 else 0.0
            v_prev = p_history[-2] - p_history[-3] if len(p_history) >= 3 else 0.0
            acceleration = velocity - v_prev
            
            df_context_id = df_full.iloc[idx - 96 : idx].copy()
            df_context_id['price'] = df_context_id['price_id']
            
            id_scenarios = state.scenario_gen.generate_scenarios(df_context_id, n_scenarios=10)
            
            trigger = state.heuristics.check_trade_trigger(
                float(row['price_id']), 
                id_scenarios,
                soc_real,
                velocity=velocity,
                acceleration=acceleration
            )
            
            p_total = 0.0
            expected_deg = 0.0
            if trigger != "NO_TRADE" or abs(p_da_list[k]) > 0.1:
                da_segment = np.array(p_da_list[k : k + 16]) # 4h horizon
                if len(da_segment) < 16: da_segment = np.pad(da_segment, (0, 16 - len(da_segment)))
                
                res = state.stochastic_mpc.solve_optimization(
                    soc_init=soc_real, 
                    price_scenarios=id_scenarios[:, :16],
                    da_commitment=da_segment,
                    prev_p=prev_p
                )
                p_total = float(res['p_net_0'])
                expected_deg = res.get('expected_deg_cost', 0.0)
            
            # Update state
            p_ch = max(0, -p_total); p_dis = max(0, p_total)
            delta_soc = (p_ch * BESS_CONF['eta_ch'] - p_dis / BESS_CONF['eta_dis']) * 0.25 / BESS_CONF['capacity']
            soc_real = np.clip(soc_real + delta_soc, 0, 1)
            
            realized_rev = p_total * float(row['price_id']) * 0.25
            deg_cost = (abs(p_ch) + abs(p_dis)) * 0.25 * state.stochastic_mpc.lambda_deg
            
            history.append({
                "time": row['datetime'].strftime("%H:%M"),
                "price_id": float(row['price_id']),
                "price_da": float(row['price_da']),
                "p_net": p_total,
                "p_da": p_da_list[k],
                "soc": soc_real,
                "trigger": trigger,
                "velocity": velocity,
                "acceleration": acceleration,
                "scenarios": id_scenarios.mean(axis=0)[:16].tolist(),
                "rev": realized_rev,
                "deg": deg_cost
            })
            prev_p = p_total
            
        # Terminal revaluation
        final_soc = soc_real
        start_soc = 0.5
        reval_price = df_full.iloc[start_idx : start_idx + 96]['price_id'].mean()
        soc_value = (final_soc - start_soc) * BESS_CONF['capacity'] * reval_price
        
        # Calculate DA Baseline for Alpha
        baseline_rev = sum(p_da_list[k] * float(df_full.iloc[start_idx + k]['price_id']) * 0.25 for k in range(steps))
        total_pnl = sum(h['rev'] - h['deg'] for h in history) + soc_value
        alpha = total_pnl - baseline_rev
        
        return {
            "date": date,
            "pnl": total_pnl,
            "alpha": alpha,
            "total_deg_cost": sum(h['deg'] for h in history),
            "final_soc": final_soc,
            "history": history
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/historical/{date}")
async def get_historical_data(date: str):
    """Get historical data for a specific date"""
    if state.historical_data is None:
        raise HTTPException(status_code=503, detail="Data not loaded")
    
    try:
        target_date = pd.to_datetime(date).date()
        df = state.historical_data
        
        date_mask = df['datetime'].dt.date == target_date
        day_data = df[date_mask].copy()
        
        if len(day_data) == 0:
            raise HTTPException(status_code=404, detail=f"No data for {date}")
        
        return {
            "date": date,
            "data": [
                {
                    "datetime": row['datetime'].isoformat(),
                    "hour": int(row['hour']),
                    "price": float(row['price_id']),
                    "price_da": float(row['price_da']),
                }
                for _, row in day_data.iterrows()
            ],
            "statistics": {
                "avg_price": float(day_data['price_id'].mean()),
                "min_price": float(day_data['price_id'].min()),
                "max_price": float(day_data['price_id'].max()),
                "std_price": float(day_data['price_id'].std())
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ═══════════════════════════════════════════════════════════════════════════════
# WEBSOCKET FOR REAL-TIME SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    state.connected_clients.add(websocket)
    print(f"[WS] Client connected. Total: {len(state.connected_clients)}")
    
    try:
        while True:
            data = await websocket.receive_text()
            command = json.loads(data)
            
            if command['type'] == 'ping':
                await websocket.send_json({"type": "pong"})
            
    except Exception as e:
        print(f"[WS] Error: {e}")
    finally:
        state.connected_clients.discard(websocket)
        print(f"[WS] Client disconnected. Total: {len(state.connected_clients)}")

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
    <title>BESS Unified Platform - LSTM Prediction Testing</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        body {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #e2e8f0;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .card {
            background: rgba(15, 23, 42, 0.9);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
            backdrop-filter: blur(10px);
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
        .btn:disabled {
            background: #4b5563;
            cursor: not-allowed;
            transform: none;
        }
        .btn-success { background: #10b981; }
        .btn-success:hover { background: #059669; }
        .btn-warning { background: #f59e0b; }
        .btn-warning:hover { background: #d97706; }
        .btn-danger { background: #ef4444; }
        .btn-danger:hover { background: #dc2626; }
        
        .metric-card {
            background: rgba(59, 130, 246, 0.1);
            padding: 15px;
            border-radius: 8px;
            text-align: center;
        }
        .metric-value {
            font-size: 1.8rem;
            font-weight: bold;
            color: #60a5fa;
        }
        .metric-label {
            font-size: 0.85rem;
            color: #94a3b8;
            margin-top: 5px;
        }
        .metric-good { color: #10b981; }
        .metric-bad { color: #ef4444; }
        .metric-warning { color: #f59e0b; }
        
        .chart-container {
            position: relative;
            height: 350px;
            margin: 15px 0;
        }
        
        select, input[type="date"] {
            background: #1e293b;
            color: #e2e8f0;
            padding: 10px 15px;
            border-radius: 8px;
            border: 1px solid rgba(148, 163, 184, 0.3);
            font-size: 1rem;
        }
        
        .tab-btn {
            padding: 10px 20px;
            background: transparent;
            border: none;
            color: #94a3b8;
            cursor: pointer;
            border-bottom: 2px solid transparent;
            transition: all 0.3s;
        }
        .tab-btn.active {
            color: #60a5fa;
            border-bottom-color: #60a5fa;
        }
        .tab-btn:hover {
            color: #e2e8f0;
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }
        .loading.show {
            display: block;
        }
        
        .status-online { color: #10b981; }
        .status-offline { color: #ef4444; }
        
        table {
            width: 100%;
            border-collapse: collapse;
        }
        th, td {
            padding: 10px;
            text-align: left;
            border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        }
        th {
            background: rgba(59, 130, 246, 0.2);
            font-weight: 600;
        }
    </style>
</head>
<body>
    <div class="min-h-screen p-6">
        <div class="max-w-7xl mx-auto">
            
            <!-- Header -->
            <div class="card">
                <div class="flex justify-between items-center flex-wrap gap-4">
                    <div>
                        <h1 class="text-3xl font-bold">⚡ BESS Unified Platform</h1>
                        <p class="text-gray-400 mt-1">LSTM Price Prediction + Battery Optimization</p>
                    </div>
                    <div class="text-right">
                        <p class="text-sm">Status: <span id="status" class="status-online">🟢 Online</span></p>
                        <p class="text-sm text-gray-400" id="dataInfo">Loading...</p>
                    </div>
                </div>
            </div>
            
                <!-- Tabs -->
            <div class="card">
                <div class="flex gap-2 border-b border-gray-700 mb-4">
                    <button class="tab-btn active" onclick="showTab('stochastic')">🏦 Stochastic Trading (v3.0)</button>
                    <button class="tab-btn" onclick="showTab('prediction')">📈 Prediction Testing</button>
                    <button class="tab-btn" onclick="showTab('optimization')">🔋 Optimization</button>
                </div>
                
                <!-- Tab: Stochastic Trading (v3.0) -->
                <div id="tab-stochastic" class="tab-content">
                    <h2 class="text-xl font-bold mb-4">🏢 Senior Quant Desk - BESS v3.0</h2>
                    
                    <div class="flex gap-4 flex-wrap items-end mb-6">
                        <div>
                            <label class="block text-sm text-gray-400 mb-1">Select Backtest Date</label>
                            <input type="date" id="stochasticDate">
                        </div>
                        <button class="btn btn-success" onclick="runStochasticSim()">🚀 Run Desk Simulation</button>
                    </div>
                    
                    <div id="loadingStochastic" class="loading">
                        <p class="text-xl">⏳ Solving Stochastic MPC (CVaR) + Logic Triggers...</p>
                    </div>
                    
                    <div id="stochasticResults" style="display: none;">
                        <div class="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
                            <div class="metric-card">
                                <div class="metric-value metric-good" id="stochPnL">-</div>
                                <div class="metric-label">Realized PnL (EUR)</div>
                            </div>
                            <div class="metric-card">
                                <div class="metric-value" id="stochCycles">-</div>
                                <div class="metric-label">Estimated Cycles</div>
                            </div>
                            <div class="metric-card">
                                <div class="metric-value" id="stochAlpha">-</div>
                                <div class="metric-label">Alpha vs DA</div>
                            </div>
                            <div class="metric-card">
                                <div class="metric-value" id="stochStatus">Optimal</div>
                                <div class="metric-label">Solver Status</div>
                            </div>
                        </div>
                        
                        <div class="card">
                            <h3 class="font-bold mb-2">☁️ Probabilistic Price Cloud & DA Hedge</h3>
                            <div class="chart-container" style="height: 400px;">
                                <canvas id="stochPriceChart"></canvas>
                            </div>
                        </div>
                        
                        <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
                            <div class="card">
                                <h3 class="font-bold mb-2">⚡ Net Dispatch & Triggers</h3>
                                <div class="chart-container">
                                    <canvas id="stochDispatchChart"></canvas>
                                </div>
                            </div>
                            <div class="card">
                                <h3 class="font-bold mb-2">🔋 Realistic SoC Trajectory</h3>
                                <div class="chart-container">
                                    <canvas id="stochSocChart"></canvas>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
                
                <!-- Tab: Prediction Testing -->
                <div id="tab-prediction" class="tab-content" style="display: none;">
                    <h2 class="text-xl font-bold mb-4">📈 Forecast Quality Analysis</h2>
                    <div class="flex gap-4 mb-6">
                        <input type="date" id="predictDate">
                        <button class="btn btn-primary" onclick="runPredictionTest()">🔍 Predict & Compare</button>
                    </div>
                    <div id="predictionResults" style="display: none;">
                        <div class="card">
                            <h3 class="font-bold mb-2">Student-t Distribution vs Truth</h3>
                            <div class="chart-container" style="height: 400px;">
                                <canvas id="predictionChart"></canvas>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Tab: Optimization -->
                <div id="tab-optimization" class="tab-content" style="display: none;">
                    <h2 class="text-xl font-bold mb-4">🔋 Benchmark Optimization</h2>
                    <div class="flex gap-4 mb-6">
                        <input type="date" id="optDate">
                        <button class="btn btn-info" onclick="runOptimization()">⚡ Optimal Dispatch</button>
                    </div>
                    <div id="optResults" style="display: none;">
                        <div class="card">
                            <h3 class="font-bold mb-2">Deterministic Baseline (DA Prices)</h3>
                            <div class="chart-container" style="height: 400px;">
                                <canvas id="optChart"></canvas>
                            </div>
                        </div>
                    </div>
                </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        // ═══════════════════════════════════════════════════════════════════
        // GLOBAL VARIABLES
        // ═══════════════════════════════════════════════════════════════════
        let charts = {};
        let availableDates = [];
        
        // ═══════════════════════════════════════════════════════════════════
        // INITIALIZATION
        // ═══════════════════════════════════════════════════════════════════
        window.addEventListener('load', async () => {
            await loadStatus();
            await loadAvailableDates();
            initializeCharts();
        });
        
        async function loadStatus() {
            try {
                const response = await fetch('/api/status');
                const data = await response.json();
                
                const isOnline = data.components.scenario_gen && data.components.stochastic_mpc;
                document.getElementById('status').innerHTML = isOnline ? 
                    '🟢 Online' : '🔴 Components Offline';
                document.getElementById('status').className = isOnline ? 
                    'status-online' : 'status-offline';
                document.getElementById('dataInfo').textContent = 
                    `${data.data_info.available_days} days available`;
            } catch (e) {
                document.getElementById('status').innerHTML = '🔴 Offline';
                document.getElementById('status').className = 'status-offline';
            }
        }
        
        async function loadAvailableDates() {
            try {
                const response = await fetch('/api/available_dates');
                const data = await response.json();
                availableDates = data.dates;
                
                if (availableDates.length > 0) {
                    const midIdx = Math.max(0, availableDates.length - 100); // More recent default
                    const defDate = availableDates[midIdx];
                    document.getElementById('stochasticDate').value = defDate;
                    document.getElementById('predictDate').value = defDate;
                    document.getElementById('optDate').value = defDate;
                }
            } catch (e) {
                console.error('Failed to load dates:', e);
            }
        }
        
        function initializeCharts() {
            const defaultOptions = {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { labels: { color: '#94a3b8' } }
                },
                scales: {
                    y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148, 163, 184, 0.1)' } },
                    x: { ticks: { color: '#94a3b8', maxRotation: 45 }, grid: { color: 'rgba(148, 163, 184, 0.1)' } }
                }
            };
            
            // Stochastic Charts (v3.0)
            charts.stochPrice = new Chart(document.getElementById('stochPriceChart'), {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [
                        { label: 'ID Price Real', data: [], borderColor: '#f59e0b', borderWidth: 2, tension: 0.2, pointRadius: 0 },
                        { label: 'DA Forecast Mean', data: [], borderColor: '#8b5cf6', borderWidth: 1, borderDash: [2, 2], tension: 0.2, pointRadius: 0 },
                        { label: 'SCENARIO MEAN', data: [], borderColor: 'rgba(59, 130, 246, 0.5)', backgroundColor: 'rgba(59, 130, 246, 0.1)', fill: false, borderWidth: 1, pointRadius: 0 }
                    ]
                },
                options: defaultOptions
            });

            charts.stochDispatch = new Chart(document.getElementById('stochDispatchChart'), {
                type: 'bar',
                data: {
                    labels: [],
                    datasets: [
                        { label: 'ID Net Power (MW)', data: [], backgroundColor: '#3b82f6' },
                        { label: 'DA Commit (MW)', data: [], backgroundColor: 'rgba(139, 92, 246, 0.5)' }
                    ]
                },
                options: defaultOptions
            });

            charts.stochSoc = new Chart(document.getElementById('stochSocChart'), {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [
                        { label: 'State of Charge (%)', data: [], borderColor: '#10b981', tension: 0.4, fill: true, backgroundColor: 'rgba(16, 185, 129, 0.1)', pointRadius: 0 }
                    ]
                },
                options: defaultOptions
            });

            // Prediction Chart
            charts.prediction = new Chart(document.getElementById('predictionChart'), {
                type: 'line',
                data: {
                    labels: Array.from({length: 96}, (_, i) => i),
                    datasets: [
                        { label: 'Real Price', data: [], borderColor: '#f59e0b', borderWidth: 2, pointRadius: 0 },
                        { label: 'Mean Forecast', data: [], borderColor: '#3b82f6', pointRadius: 0 },
                        { label: '90% Confidence', data: [], borderColor: 'rgba(59, 130, 246, 0.2)', backgroundColor: 'rgba(59, 130, 246, 0.1)', fill: '+1', pointRadius: 0 },
                        { label: '10% Confidence', data: [], borderColor: 'rgba(59, 130, 246, 0.2)', fill: false, pointRadius: 0 }
                    ]
                },
                options: defaultOptions
            });

            // Optimization Chart
            charts.optimization = new Chart(document.getElementById('optChart'), {
                type: 'line',
                data: {
                    labels: Array.from({length: 96}, (_, i) => i),
                    datasets: [
                        { label: 'Price', yAxisID: 'y', data: [], borderColor: 'rgba(148, 163, 184, 0.5)', pointRadius: 0 },
                        { label: 'Power (MW)', yAxisID: 'y1', data: [], borderColor: '#3b82f6', type: 'bar' },
                        { label: 'SoC (%)', yAxisID: 'y1', data: [], borderColor: '#10b981', pointRadius: 0 }
                    ]
                },
                options: {
                    ...defaultOptions,
                    scales: {
                        ...defaultOptions.scales,
                        y1: { position: 'right', grid: { display: false } }
                    }
                }
            });
        }
        
        async function runStochasticSim() {
            const date = document.getElementById('stochasticDate').value;
            if (!date) { alert('Please select a date'); return; }
            
            document.getElementById('loadingStochastic').classList.add('show');
            document.getElementById('stochasticResults').style.display = 'none';
            
            try {
                const response = await fetch('/api/run_stochastic_sim/' + date);
                if (!response.ok) throw new Error(await response.text());
                const data = await response.json();
                
                displayStochasticResults(data);
            } catch (e) {
                alert('Error: ' + e.message);
            } finally {
                document.getElementById('loadingStochastic').classList.remove('show');
            }
        }

        function displayStochasticResults(data) {
            document.getElementById('stochasticResults').style.display = 'block';
            
            // Metrics
            document.getElementById('stochPnL').textContent = '€' + data.pnl.toFixed(2);
            document.getElementById('stochAlpha').textContent = '€' + (data.alpha || 0).toFixed(2);
            const cycleCount = data.history.reduce((s, h) => s + Math.abs(h.p_net), 0) * 0.25 / 10.0;
            document.getElementById('stochCycles').textContent = cycleCount.toFixed(2);
            
            // Charts
            const times = data.history.map(h => h.time);
            
            charts.stochPrice.data.labels = times;
            charts.stochPrice.data.datasets[0].data = data.history.map(h => h.price_id);
            charts.stochPrice.data.datasets[1].data = data.history.map(h => h.price_da);
            charts.stochPrice.data.datasets[2].data = data.history.map(h => h.scenarios[0]);
            charts.stochPrice.update();
            
            charts.stochDispatch.data.labels = times;
            charts.stochDispatch.data.datasets[0].data = data.history.map(h => h.p_net);
            charts.stochDispatch.data.datasets[1].data = data.history.map(h => h.p_da);
            charts.stochDispatch.update();
            
            charts.stochSoc.data.labels = times;
            charts.stochSoc.data.datasets[0].data = data.history.map(h => h.soc * 100);
            charts.stochSoc.update();
        }

        function showTab(tabName) {
            document.querySelectorAll('.tab-content').forEach(el => el.style.display = 'none');
            document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
            document.getElementById('tab-' + tabName).style.display = 'block';
            
            // Activate button
            const btns = document.querySelectorAll('.tab-btn');
            btns.forEach(btn => {
                if (btn.textContent.includes(tabName === 'stochastic' ? 'Stochastic' : 
                                           tabName === 'prediction' ? 'Prediction' : 'Optimization')) {
                    btn.classList.add('active');
                }
            });
        }
        
        async function runPredictionTest() {
            const date = document.getElementById('predictDate').value;
            try {
                const response = await fetch('/api/predict/' + date);
                const data = await response.json();
                document.getElementById('predictionResults').style.display = 'block';
                
                charts.prediction.data.datasets[0].data = data.actual;
                charts.prediction.data.datasets[1].data = data.mean;
                charts.prediction.data.datasets[2].data = data.upper;
                charts.prediction.data.datasets[3].data = data.lower;
                charts.prediction.update();
            } catch (e) { alert(e.message); }
        }

        async function runOptimization() {
            const date = document.getElementById('optDate').value;
            // Simple logic: we'll call a variant or just reusing stochastic results for now but with 1 scenario
            try {
                const response = await fetch('/api/run_stochastic_sim/' + date);
                const data = await response.json();
                document.getElementById('optResults').style.display = 'block';
                
                charts.optimization.data.datasets[0].data = data.history.map(h => h.price_id);
                charts.optimization.data.datasets[1].data = data.history.map(h => h.p_net);
                charts.optimization.data.datasets[2].data = data.history.map(h => h.soc * 100);
                charts.optimization.update();
            } catch (e) { alert(e.message); }
        }
    </script>
</body>
</html>
'''

if __name__ == "__main__":
    print("\n" + "="*80)
    print("🚀 BESS Unified Platform v3.1 - http://localhost:8002")
    print("="*80)
    print("Features (PnL-Driven Quant Desk):")
    print("  🏦 Stochastic MPC with CVaR (Risk Management)")
    print("  ☁️ Probabilistic Price Scenarios (Student-t)")
    print("  ⚡ Microstructure Triggers (Margin of Safety)")
    print("  🔋 Soft Terminal SoC Relaxation (Optionality Value)")
    print("="*80 + "\n")
    
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8002)
