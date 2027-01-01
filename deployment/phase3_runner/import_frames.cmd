@echo off
setlocal
if not exist "%~dp0runtime\python.exe" (
    echo Extract the full Windows package before running this launcher.
    pause
    exit /b 1
)
"%~dp0runtime\python.exe" -I -B -X utf8 "%~dp0import_frames.py"
set "rc=%errorlevel%"
pause
exit /b %rc%
