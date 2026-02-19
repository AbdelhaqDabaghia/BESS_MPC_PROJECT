# 📋 Installation Guide - BESS Trading Platform

## 🖥️ System Requirements

- Python 3.9+
- 2GB RAM minimum
- 500MB disk space
- Modern web browser

## 🚀 Installation

### Option 1: Linux/Mac (Recommended)

```bash
# 1. Navigate to project folder
cd BESS_MPC_PROJECT

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Run the script
./launch.sh

# The dashboard will open automatically at http://localhost:8000
```

### Option 2: Windows

**Method A - Double-click (Easiest)**
```
Double-click: LAUNCH_WINDOWS.bat
```

**Method B - Command Prompt**
```
1. Open Command Prompt (cmd)
2. Navigate to project folder:
   cd C:\path\to\BESS_MPC_PROJECT
3. Run:
   python app.py
4. Open browser:
   http://localhost:8000
```

### Option 3: Manual (All Platforms)

```bash
# Install dependencies
pip install fastapi uvicorn numpy pandas lightgbm casadi websockets

# Run server
python app.py

# Open browser
http://localhost:8000
```

## ✅ Verification

After installation, you should see:

```
[INIT] Loading models...
[OK] Models loaded successfully
========================================
🚀 BESS Trading Platform - Starting on http://localhost:8000
========================================
```

## 🌐 Accessing Dashboard

1. Open your web browser
2. Go to: `http://localhost:8000`
3. You should see the BESS Trading Platform dashboard

## 🔧 Troubleshooting

### Python not found
```
Error: 'python' is not recognized
Solution: Install Python from https://www.python.org/
Make sure to check "Add Python to PATH"
```

### Port 8000 already in use
```
Error: Address already in use
Solution: 
1. Change port in app.py (line: uvicorn.run(app, port=8000))
2. Or: kill the process using port 8000
   Linux/Mac: lsof -i :8000 | grep LISTEN | awk '{print $2}' | xargs kill
   Windows: netstat -ano | findstr :8000
```

### Dependencies installation fails
```
Error: pip install fails
Solution: 
1. Update pip: python -m pip install --upgrade pip
2. Use Python 3.9+: python --version
3. Try: pip install -r requirements.txt --no-cache-dir
```

### WebSocket connection fails
```
Error: WebSocket is offline
Solution:
1. Refresh the page (Ctrl+R or Cmd+R)
2. Wait 3-5 seconds for auto-reconnect
3. Restart the backend (Ctrl+C then run again)
```

## 📊 First Time Usage

1. **Wait for models to load** (10-20 seconds)
2. **Click "Run Optimization"**
   - Should complete in 5-10 seconds
   - Check console for progress
3. **Click "Start Simulation"**
   - Real-time simulation begins
   - Charts update in real-time
4. **Observe the dashboard**
   - SoC changes over time
   - Revenue accumulates
   - Charts show live data

## 🎯 Next Steps

Once the platform is running:
- Try different optimization scenarios
- Observe how changes affect revenue
- Export data for analysis
- Integrate with real battery systems

## 💡 Tips

- **First run is slower** due to model loading
- **Charts need data** - run optimization first
- **WebSocket auto-reconnects** if connection drops
- **Refresh page** if something looks wrong

## 📞 Getting Help

If you encounter issues:
1. Check the terminal/console output
2. Open browser DevTools (F12) for JavaScript errors
3. Verify Python version: `python --version`
4. Check port: `netstat -an | grep 8000`

## 🎉 You're Ready!

The platform should now be running. Open your browser to:

```
http://localhost:8000
```

Enjoy! ⚡📊
