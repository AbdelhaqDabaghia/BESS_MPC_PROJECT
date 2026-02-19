#!/bin/bash

# ═══════════════════════════════════════════════════════════════════════════════
# SCRIPT DE LANCEMENT: BESS Trading Platform
# ═══════════════════════════════════════════════════════════════════════════════

echo ""
echo "╔═══════════════════════════════════════════════════════════════════════════╗"
echo "║         ⚡ BESS TRADING PLATFORM - REAL-TIME DASHBOARD                    ║"
echo "║                                                                           ║"
echo "║  A complete real-time monitoring and optimization platform for           ║"
echo "║  Battery Energy Storage Systems (BESS)                                   ║"
echo "╚═══════════════════════════════════════════════════════════════════════════╝"
echo ""

# Check Python
echo "[CHECK] Python version..."
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 not found!"
    echo "   Install from: https://www.python.org/"
    exit 1
fi

PYTHON_VERSION=$(python3 --version)
echo "✅ $PYTHON_VERSION"
echo ""

# Check dependencies
echo "[SETUP] Installing dependencies..."
pip install -r requirements.txt --quiet

if [ $? -eq 0 ]; then
    echo "✅ Dependencies installed"
else
    echo "❌ Failed to install dependencies"
    exit 1
fi
echo ""

# Start server
echo "╔═══════════════════════════════════════════════════════════════════════════╗"
echo "║                         🚀 STARTING SERVER                               ║"
echo "╚═══════════════════════════════════════════════════════════════════════════╝"
echo ""
echo "📍 Dashboard:      http://localhost:8000"
echo "📚 API Docs:       http://localhost:8000/docs"
echo "📊 WebSocket:      ws://localhost:8000/ws"
echo ""
echo "🎮 Controls:"
echo "   1. Click '▶ Run Optimization' to calculate the schedule"
echo "   2. Click '▶ Start Simulation' to see real-time execution"
echo "   3. Use '⏸ Pause' to pause/resume"
echo "   4. Use '🔄 Reset' to reset the battery"
echo ""
echo "💡 Tips:"
echo "   - The forecast uses LightGBM with 45 features"
echo "   - Optimizer uses CasADi with 800 kW max power"
echo "   - Battery capacity is 900 kWh (20-80% usable)"
echo "   - Real prices are loaded from ENTSO-E data"
echo ""
echo "⏳ Starting in 3 seconds... (Press Ctrl+C to cancel)"
echo ""
sleep 3

python3 app.py
