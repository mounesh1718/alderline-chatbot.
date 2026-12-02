@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Backend environment not found. Create .venv and install requirements first.
    exit /b 1
)
echo Starting backend on http://127.0.0.1:8000. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m uvicorn main:app --reload --port 8000 --log-level warning --no-access-log
