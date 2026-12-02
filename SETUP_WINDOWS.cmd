@echo off
cd /d "%~dp0"
where py >nul 2>nul
if not errorlevel 1 (
  py -3 setup_project.py
) else (
  python setup_project.py
)
if errorlevel 1 (
  echo Setup did not finish. See the error above and START_HERE.md.
  pause
  exit /b 1
)
echo Setup complete. Run START_PROJECT.cmd.
pause
