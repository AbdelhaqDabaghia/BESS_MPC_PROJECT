# Quick Start Guide - BESS MPC Project

## 🚀 Get Started in 5 Minutes

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> Note: If CasADi installation fails, try: `pip install casadi --no-cache-dir`

### 2. Run Simulation (Level 0)

This is the **fastest way** to see results - no hardware needed.

```bash
python level0_simulation/run_simulation.py
```

**What happens:**
- Generates 7 days of realistic data
- Runs Day-Ahead optimizer
- Runs MPC in real-time
- Compares performance
- Results saved to `data/level0_results.pkl`

**Expected output:**
```
═════════════════════════════════════════════
COMPARISON: MPC vs DAY-AHEAD
═════════════════════════════════════════════
Day-Ahead Revenue:    €  234.56
MPC Revenue:          €  242.18
Gain (€):             €    7.62
Gain (%):                3.25%
```

### 3. Run Hardware-In-Loop (Level 1)

This simulates real-time communication between grid and MPC.

**Terminal 1 - Start Grid Simulator:**
```bash
python level1_hil/grid_server.py
```

**Terminal 2 - Start MPC Controller:**
```bash
python level1_hil/mpc_client.py
```

**What happens:**
- Grid simulator generates realistic profiles
- MPC controller sends commands every 15 minutes
- Real-time communication via sockets
- Useful for testing control logic

---

## 📊 Configuration

Edit `common/config.py` to customize:

```python
# Battery
BATTERY = {
    'capacity_kwh': 100,              # Your BESS size
    'max_power_kw': 50,              # Max charge/discharge
    'min_soc': 0.1,                  # Minimum 10%
    'max_soc': 0.95,                 # Maximum 95%
}

# MPC
MPC = {
    'horizon_steps': 16,             # 4 hours (15min × 16)
    'resolution_minutes': 15,
}

# Market
MARKET = {
    'min_price_eur_mwh': 20,
    'max_price_eur_mwh': 300,
}
```

---

## 📈 Analyze Results

### View Simulation Results

```python
from common.utils import load_results
import matplotlib.pyplot as plt

# Load results
results = load_results('level0_results.pkl')

# Plot comparison
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Revenue comparison
strategies = ['day_ahead', 'mpc', 'rule_based']
revenues = [results[s]['revenue_total'] for s in strategies]
axes[0].bar(strategies, revenues)
axes[0].set_ylabel('Revenue (€)')
axes[0].set_title('Revenue Comparison')

# SoC comparison
for strategy in strategies:
    soc_data = results[strategy]['history']['soc_pct']
    axes[1].plot(soc_data, label=strategy, alpha=0.7)

axes[1].set_ylabel('SoC (%)')
axes[1].set_xlabel('Time (15min steps)')
axes[1].legend()
axes[1].set_title('SoC Trajectory')

plt.tight_layout()
plt.show()
```

---

## 🔧 Common Tasks

### Load Sample Data

```python
from common.utils import generate_sample_data
import pandas as pd

# Generate 7 days of data
df = generate_sample_data(days=7)

# Or load existing data
df = pd.read_csv('data/sample_data.csv')
```

### Run MPC on Custom Data

```python
from common.mpc_solver import MPCController

mpc = MPCController(horizon=16)

state = {'soc': 0.5, 'voltage': 400}
forecast = {
    'price': [100, 105, 110, ...],
    'pv': [10, 20, 30, ...],
    'demand': [40, 41, 42, ...]
}

power_setpoint = mpc.compute(state, forecast)
```

### Compare with Rule-Based

```python
from common.mpc_solver import SimpleRuleBasedController

rule_based = SimpleRuleBasedController()
action = rule_based.compute(state, forecast)
```

---

## 🐛 Troubleshooting

### ImportError: No module named 'casadi'

```bash
pip install casadi --no-cache-dir
```

### Socket already in use (Level 1)

```bash
# Find process on port 5000
lsof -i :5000

# Kill it
kill -9 <PID>
```

### MPC returns 0 (no action)

- Check SoC is in valid range (0.1-0.95)
- Check forecast arrays have correct length
- Enable debug logging in `config.py`

### Level 0 too slow

Edit `common/config.py`:
```python
SIMULATION = {
    'days_to_simulate': 3,  # Reduce from 7
    'speed_factor': 1.0,
}
```

---

## 📚 Next Steps

1. **Understand Level 0** - How MPC vs Day-Ahead perform
2. **Try Level 1** - See real-time communication
3. **Integrate your data** - Replace sample data with real forecasts
4. **Tune MPC parameters** - Optimize for your market
5. **Deploy Level 3** - Connect to real BESS

---

## 💡 Tips

- **Start with Level 0**: Validate strategy before real hardware
- **Use debug logging**: Set `LOGGING['log_level'] = 'DEBUG'`
- **Save results**: `save_results(results, 'my_test.pkl')`
- **Plot often**: Use `common.plotter` for visualization

---

## 🎯 Performance Targets

| Metric | Target | Range |
|--------|--------|-------|
| Gain vs DA | +3% | 1-8% |
| Revenue/kWh | €0.2-0.4 | Varies by market |
| SoC utilization | 70-85% | >60% good |
| Response time | <15min | Depends on horizon |

---

## 🆘 Need Help?

1. Check logs: `tail logs/bess_mpc.log`
2. Read code comments
3. Try debug mode
4. Check configuration

Good luck! 🚀
