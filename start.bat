@echo off
REM Whisper Recorder launcher (Windows / Vulkan build)
REM Usage: double-click or run from any cmd prompt.

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Run: python -m venv .venv ^&^& .venv\Scripts\pip install -e .
    pause
    exit /b 1
)

if not exist ".env" (
    echo [ERROR] .env not found. Copy .env.example and fill in keys.
    pause
    exit /b 1
)

echo ===============================================
echo  Whisper Recorder
echo  http://127.0.0.1:8100
echo  Press Ctrl+C to stop.
echo ===============================================
echo.

".venv\Scripts\python.exe" main.py
