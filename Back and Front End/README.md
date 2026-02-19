# ⚡ BESS Trading Platform - Real-Time Dashboard

Une plateforme complète de monitoring et d'optimisation en temps réel pour systèmes de stockage d'énergie en batterie (BESS).

## 🚀 Quick Start (3 étapes)

### Step 1: Installation des dépendances
```bash
pip install -r requirements.txt
```

### Step 2: Lancement du serveur
```bash
# Linux/Mac
./launch.sh

# Windows
python app.py
```

### Step 3: Accès au dashboard
```
Ouvrir: http://localhost:8000
```

## 🎮 Utilisation

1. **Run Optimization**: Lance l'algorithme d'optimisation
2. **Start Simulation**: Démarre la simulation temps réel
3. **Pause/Resume**: Pause la simulation
4. **Reset**: Réinitialise la batterie

## 📊 Features

- ✅ Real-time monitoring avec WebSocket
- ✅ Optimization CasADi (800 kW)
- ✅ Price Forecasting (LightGBM)
- ✅ Interactive Charts
- ✅ Battery Simulation
- ✅ Responsive Design

## 📈 Specs

- **Battery Capacity**: 900 kWh
- **Max Power**: 800 kW
- **SoC Range**: 20-80%
- **Efficiency**: 94% round-trip
- **Port**: 8000
- **URL**: http://localhost:8000

## 🔧 Architecture

```
Backend (FastAPI + WebSocket)
├─ Optimizer CasADi
├─ Forecaster LightGBM
├─ ENTSO-E Data
└─ REST API

Frontend (HTML/JS/Chart.js)
├─ Dashboard Responsive
├─ Interactive Charts
└─ Real-time Updates
```

## 📞 Support

Si la connexion échoue:
1. Vérifier que Python 3 est installé
2. Vérifier que le port 8000 est libre
3. Relancer le serveur

## 📄 License

Part of BESS MPC Optimization Suite

---

**Prêt à trader? ⚡📊**
