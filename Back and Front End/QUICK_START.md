# ⚡ Quick Start - BESS Scheduler

## 30 secondes pour commencer

### 1. Installation (30 sec)

```bash
cd BESS_MPC_PROJECT
pip install -r requirements.txt
```

### 2. Lancement (10 sec)

```bash
python app.py
```

### 3. Dashboard (immédiat)

Ouvrir: **http://localhost:8000**

## Fait!

Ton dashboard est live! 🎉

---

## Utilisation

### Step 1: Run Optimization

Clique sur **"▶ Run Optimization"**
- Charge les vraies données
- Forecast avec IA
- Optimize le schedule

### Step 2: Start Simulation

Clique sur **"▶ Start Simulation"**
- Simule 24 heures
- Updates temps réel
- Charts live

### Step 3: Observe

Regarde:
- SoC% change ↑↓
- Power affichée ⚡
- Revenue accumule 💰

---

## Metrics

| Card | Meaning |
|------|---------|
| SoC (%) | Battery charge level |
| Power (kW) | Current power |
| Revenue (€) | Total earnings |
| Time (HH:MM) | Simulation time |

---

## Troubleshooting

**Dashboard offline?**
```bash
curl http://localhost:8000/api/status
```

**Stuck?**
```bash
# Restart
Ctrl+C
python app.py
```

---

## Next Steps

- Check `README.md` for full documentation
- Explore charts and data
- Modify battery parameters in `app.py`
- Run multiple days

---

**Happy trading! ⚡📊**
