@echo off
REM Run the SLAM pipeline on a user-provided dataset folder.
cd /d "%~dp0"
if "%~1"=="" (
  echo Usage: run_pipeline.bat datasets\my_session
  echo Add your own dataset under datasets\ and pass its folder path.
  pause
  exit /b 1
)
if not exist .venv ( py -3 -m venv .venv || python -m venv .venv )
call .venv\Scripts\activate.bat
pip install -r requirements.txt
python -m vislam.pipeline --dataset "%~1"
if errorlevel 1 exit /b 1
python tools\run_benchmark.py 5
python tests\run_tests.py
pause
