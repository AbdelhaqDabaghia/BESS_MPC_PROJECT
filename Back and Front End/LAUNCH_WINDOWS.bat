@echo off
cls
echo.
echo ╔══════════════════════════════════════════════════════════════════════════╗
echo ║         ⚡ BESS TRADING PLATFORM - REAL-TIME DASHBOARD                  ║
echo ╚══════════════════════════════════════════════════════════════════════════╝
echo.

python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python not found!
    echo    Install from: https://www.python.org/
    echo    Make sure to check "Add Python to PATH" during installation
    pause
    exit /b 1
)

echo ✅ Python found

echo.
echo [SETUP] Installing dependencies...
pip install -r requirements.txt

echo.
echo ✅ Dependencies installed

echo.
echo ╔══════════════════════════════════════════════════════════════════════════╗
echo ║                         🚀 STARTING SERVER                              ║
echo ╚══════════════════════════════════════════════════════════════════════════╝
echo.
echo 📍 Dashboard:      http://localhost:8000
echo 📊 WebSocket:      ws://localhost:8000/ws
echo.
echo 🎮 Controls:
echo    1. Click '▶ Run Optimization' to calculate the schedule
echo    2. Click '▶ Start Simulation' to see real-time execution
echo    3. Use '⏸ Pause' to pause/resume
echo    4. Use '🔄 Reset' to reset the battery
echo.
echo ⏳ Starting in 3 seconds...
echo.
timeout /t 3

python app.py
pause
