@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if "%~1"=="--self-test" goto check
if not "%~1"=="" exit /b 1
if not exist "runtime\pythonw.exe" goto missing
if not exist "app\player_panel.py" goto missing
start "" "runtime\pythonw.exe" -I -B -X utf8 "app\player_panel.py"
exit /b %errorlevel%
:check
"runtime\python.exe" -I -B -X utf8 "app\check_portable.py"
exit /b %errorlevel%
:missing
echo PVPBOT: Extract the complete ZIP before starting.
pause
exit /b 1
