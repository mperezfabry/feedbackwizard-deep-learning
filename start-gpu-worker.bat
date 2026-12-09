@echo off
setlocal
cd /d "%~dp0backend"
if not defined WORKER_SERVER set "WORKER_SERVER=http://localhost:8000"
if not defined WORKER_TOKEN (
  echo Set WORKER_TOKEN locally to match the backend before starting the worker.
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Set up the backend virtual environment first; see README.md.
  exit /b 1
)
".venv\Scripts\python.exe" -m app.worker
