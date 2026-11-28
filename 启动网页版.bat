@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
title Doc QA Agent - Web UI

echo ==============================================
echo   Doc QA Agent  (RAG + Function Calling)
echo ==============================================
echo.

python --version >nul 2>&1
if errorlevel 1 goto nopython

python -c "import streamlit, numpy" >nul 2>&1
if errorlevel 1 echo [!] Missing dependencies, installing...
if errorlevel 1 python -m pip install -r requirements.txt

echo [1/2] Building index from .\data ...
python run_build_index.py
if errorlevel 1 goto noindex

echo.
echo [2/2] Starting web UI ...
echo       URL: http://localhost:8501
echo       Close this window to stop the service.
echo.
start "" /min cmd /c "timeout /t 8 >nul & start http://localhost:8501"
streamlit run src/ui.py
exit /b 0

:nopython
echo [X] Python not found. Install Python 3.9+ and add it to PATH.
pause
exit /b 1

:noindex
echo.
echo [X] Index build failed. Read the error above, then run: python check_env.py
pause
exit /b 1
