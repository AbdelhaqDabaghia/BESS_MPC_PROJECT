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

## ⚙️ MPC Solver

The project uses **CasADi** for MPC optimization:

```python
from common.mpc_solver import MPCController

controller = MPCController(
    horizon=16,  # 4 hours with 15-min resolution
    capacity=100,
    max_power=50
)

action = controller.compute(state, forecast)
```

## 🧪 Testing

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_mpc_solver.py -v
```

## 📊 Data Format

Input CSV should contain:
```
timestamp,pv_forecast,pv_actual,demand_forecast,demand_actual,price
2025-12-18T00:00:00Z,0,0,4.5,4.5,100
...
```

## 🛡️ Safety Features

- SoC limits (min/max)
- Power ramp limits
- Emergency shutdown
- Failsafe modes

## 📚 Documentation

- `docs/ARCHITECTURE.md` - System design
- `docs/MPC_THEORY.md` - MPC formulation
- `docs/API.md` - Code API reference

## 🤝 Contributing

Modifications welcome! Please:
1. Test on level0 first
2. Validate with sample data
3. Update documentation

## ⚖️ Legal

This code is for research/pilot only. 
For production deployment, ensure compliance with:
- Grid Code (EN 50160)
- Local TSO/DSO requirements
- CE certification

## 📧 Contact

For questions: [Your email]

---

**Last updated**: 2025-12-20
**Status**: Beta (Level 0-1 tested, Level 3 framework only)
