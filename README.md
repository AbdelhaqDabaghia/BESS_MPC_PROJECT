# BESS MPC RL Project - Complete Implementation

A comprehensive implementation of Model Predictive Control (MPC) with Reinforcement Learning for Battery Energy Storage Systems (BESS).

## 📋 Project Structure

```
BESS_MPC_PROJECT/
├── level0_simulation/      # Pure simulation (no hardware)
├── level1_hil/            # Hardware-in-Loop
├── level2_powerline/      # Powerline simulation
├── level3_pilot/          # Real BESS pilot
├── common/                # Shared modules
├── data/                  # Sample data & results
├── docs/                  # Documentation
├── tests/                 # Unit tests
├── requirements.txt       # Dependencies
└── README.md             # This file
```

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run Simulation (Level 0)

```bash
python level0_simulation/run_simulation.py
```

### Run HIL Demo (Level 1)

```bash
# Terminal 1: Start grid simulator
python level1_hil/grid_server.py

# Terminal 2: Start MPC controller
python level1_hil/mpc_client.py
```

## 📊 Features

### Level 0: Pure Simulation
- ✅ Day-ahead optimizer baseline
- ✅ MPC time-real controller
- ✅ Parallel comparison
- ✅ Performance metrics

### Level 1: Hardware-In-Loop
- ✅ Real-time socket communication
- ✅ Grid simulator with realistic dynamics
- ✅ MPC controller integration
- ✅ Safety checks

### Level 2: Powerline Simulation
- ⏳ Coming soon (requires Typhoon HIL or similar)

### Level 3: Real Pilot
- ⏳ Production-ready code (requires physical BESS)

## 🎯 Key Results

### Expected Performance Gains

| Scenario | Gain |
|----------|------|
| Nominal conditions | +1-2% |
| PV deviations | +3-5% |
| Peak demand | +2-4% |
| Price arbitrage | +5-15% |

### Validation Metrics

- **Revenue comparison**: Day-ahead vs MPC
- **SoC management**: Violations and efficiency
- **Power smoothness**: Ramp rates and cycles
- **Grid stability**: Frequency support

## 🔧 Configuration

Edit `common/config.py` to customize:
- Battery capacity (kWh)
- Max power (kW)
- MPC horizon
- Market parameters

## 📈 Plotting Results

```python
from common.plotter import plot_comparison
plot_comparison('results.pkl')
```

# ⚡ MPC v3 — Post-Clearing Re-Optimization Framework (BESS)

## 📌 Overview

`mpc_cvar_directional.py — v3 POST-CLEARING RE-OPTIMIZATION`

This project implements a full multi-market control architecture for a  
Battery Energy Storage System (BESS) combining:

- 📈 Probabilistic Day-Ahead LSTM (Student-t)
- 🧮 CasADi-based Day-Ahead Optimization
- 🔁 Deterministic Post-Clearing Re-Optimization
- ⚡ Intraday MPC (pure profit strategy with timing filter)

The design strictly separates structural feasibility from opportunistic trading.

---

# 🏗 Architecture

## 🌙 Evening (Day J-1) — Day-Ahead Planning

### 1️⃣ Probabilistic LSTM (Student-t)
- Forecast horizon: 96 steps (15-min resolution)
- Outputs: μ, σ, ν (heavy-tailed distribution)
- Robust modeling of extreme price events

### 2️⃣ CasADi Day-Ahead Optimization
Inputs:
- Predicted prices
- Initial SOC (carry-over)

Features:
- Battery operational constraints
- SOC centering penalty
- Soft constraints via slack variables
- Cycle limitation

Output:
- `da_schedule_planned`

---

## ☀️ Day J — After Market Clearing

### 3️⃣ Clearing Simulation
Accepted Day-Ahead positions are locked.

### 4️⃣ Deterministic Post-Clearing Re-Optimization
- Accepted DA trades become hard constraints
- Minimal SOC correction injections
- Global feasibility guaranteed
- No re-solve instability

### 5️⃣ Execution on Real Prices
- Real DA profit
- SOC preparation cost
- Physical SOC consistency

---

## ⚡ Intraday Trading Layer

### 6️⃣ Intraday MPC — Profit Only
- No SOC repair (already guaranteed)
- Mean reversion strategy when spread > threshold
- LSTM directional timing filter
- Opportunistic trade execution

### 7️⃣ SOC Carry-Over
Final real SOC becomes next-day initial SOC.

---

# 🔋 Battery Parameters

| Parameter        | Value     |
|------------------|----------|
| Capacity         | 2000 kWh |
| Max Power        | 800 kW   |
| SOC bounds       | 20%–80%  |
| Charge efficiency| 95%      |
| Discharge efficiency | 95% |
| Time step        | 15 min   |

---

# 🧠 Core Modules

### 🔹 Day-Ahead CasADi Optimizer
- Revenue maximization
- SOC centering penalty
- Slack-based soft constraints
- Cycle constraint enforcement

### 🔹 Clearing Simulation
- Lock accepted positions

### 🔹 Post-Clearing Re-Optimization
- Minimal deterministic correction
- Guaranteed feasibility
- Limited correction budget

### 🔹 Plan Execution
- Realized DA profit
- SOC preparation cost
- Final physical SOC validation

### 🔹 Intraday MPC Profit Engine
- Adaptive mean reversion
- LSTM-based directional filter
- Intraday cycle management

### 🔹 Intraday LSTM
- Sequential delta prediction
- Timing optimization
- Directional filtering

### 🔹 Day-Ahead Student-t LSTM
- Heavy-tail modeling
- Multi-horizon probabilistic forecast
- 96-step prediction

---

# 🎯 Design Philosophy (v3)

Clear separation between:

- 📈 Structural optimization (Day-Ahead)
- 🔒 Physical feasibility guarantees
- 💰 Opportunistic intraday trading
- 🔁 Realistic multi-day SOC propagation

The architecture avoids infeasibility after clearing while preserving trading flexibility.

---

# 🧪 Run Example

```bash
python mpc_cvar_directional.py \
  --da_data data_da.csv \
  --id_data data_id.csv \
  --id_model lstm_intraday.pt \
  --da_model lstm_studentt.pt \
  --days 60
```

---

# 📊 Outputs

- Day-Ahead realized profit
- SOC preparation cost
- Intraday profit
- Total daily profit
- Directional accuracy
- Clearing acceptance rate
- Trades per day
- Final SOC

---

# 🔬 Technical Highlights

- Deterministic minimal post-clearing repair
- Always physically feasible SOC trajectory
- Decoupled intraday profit engine
- Student-t heavy-tail modeling for energy markets
- Multi-horizon hybrid ML + MPC framework

---

# 🏷 Research Positioning

This project lies at the intersection of:

- Stochastic Optimization
- Model Predictive Control (MPC)
- Probabilistic Machine Learning
- Energy Market Microstructure
- Multi-market BESS optimization

---

## 🚀 Author

Abdelhaq Dabaghia  
Research-focused MPC & Energy Systems Optimization
