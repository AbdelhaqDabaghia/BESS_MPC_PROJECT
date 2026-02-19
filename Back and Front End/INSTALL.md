# Installation Guide

## Windows

### 1. Install Python
- Download from: https://www.python.org/
- Version: 3.9+
- **Important**: Check "Add Python to PATH" during installation

### 2. Install CasADi (important!)
```bash
pip install casadi
```

### 3. Install other dependencies
```bash
pip install -r requirements.txt
```

### 4. Run
```bash
python app.py
```

### 5. Open browser
```
http://localhost:8000
```

---

## Linux / Mac

### 1. Install Python (if not installed)

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install python3 python3-pip
```

**Mac:**
```bash
brew install python3
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Make launch script executable
```bash
chmod +x launch.sh
```

### 4. Run
```bash
./launch.sh
# or
python3 app.py
```

### 5. Open browser
```
http://localhost:8000
```

---

## Docker (Optional)

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["python", "app.py"]
```

Build and run:
```bash
docker build -t bess-scheduler .
docker run -p 8000:8000 bess-scheduler
```

---

## Troubleshooting

### "command not found: python"
- Use `python3` instead of `python`
- Or add Python to PATH

### "ModuleNotFoundError: casadi"
```bash
pip install casadi --upgrade
```

### "Port 8000 already in use"
```bash
# Linux/Mac
lsof -i :8000
kill -9 <PID>

# Windows
netstat -ano | findstr :8000
taskkill /PID <PID> /F
```

### Still stuck?
Check the full README.md in the project root

---

**Ready?** 🚀
```bash
python app.py
```
