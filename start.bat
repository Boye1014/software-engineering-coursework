@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python not found. Install Python 3.10+ and add it to PATH.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating virtual environment .venv ...
  python -m venv .venv || goto :fail
)

.venv\Scripts\python.exe -c "import flask, ultralytics" >nul 2>nul
if errorlevel 1 (
  echo [2/3] Installing dependencies, first run takes several minutes ...
  .venv\Scripts\python.exe -m pip install --upgrade pip >nul
  .venv\Scripts\python.exe -m pip install -r requirements.txt || goto :fail
) else (
  echo [2/3] Dependencies already installed.
)

echo [3/3] Starting http://127.0.0.1:5000  (close this window to stop)
start "" cmd /c "timeout /t 3 >nul & start http://127.0.0.1:5000"
.venv\Scripts\python.exe app.py
goto :eof

:fail
echo [ERROR] Startup failed, see messages above.
pause
exit /b 1
