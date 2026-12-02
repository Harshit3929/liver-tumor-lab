@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First run: install Python 3.11 or newer and run SETUP_WINDOWS.cmd.
  echo See START_HERE.md for full instructions.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" run_website.py
if errorlevel 1 pause
