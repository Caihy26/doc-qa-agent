@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
title Doc QA Agent - CLI

echo ==============================================
echo   Doc QA Agent  (command line)
echo ==============================================
echo.

python run_chat.py
echo.
pause
exit /b 0
