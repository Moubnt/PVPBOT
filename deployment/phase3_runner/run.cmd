@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist "runtime\python.exe" (
  echo Extract the full Windows package before running this launcher.
  pause
  exit /b 1
)
"runtime\python.exe" -B -X utf8 "panel.py"
if errorlevel 1 pause
endlocal
