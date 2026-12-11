@echo off
REM ==== IE415 VI-SLAM Studio - double-click to start (Windows) ====
cd /d "%~dp0"
if not exist .venv (
  echo Creating virtual environment ...
  py -3 -m venv .venv || python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip >nul
pip install -r requirements.txt
echo.
echo Opening http://localhost:5000  (close this window to stop the app)
python webapp\server.py
pause
