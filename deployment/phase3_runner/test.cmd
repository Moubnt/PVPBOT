@echo off
setlocal
cd /d "%~dp0" || exit /b 1
"runtime\python.exe" -B -X utf8 panel.py --check-ui
if errorlevel 1 goto :problem
if not exist "data\frame_data\1.17\catalog.json.gz" (
  echo Frame data not prepared. Open the panel and load the model once, or run import_frames.cmd.
  goto :problem
)
"runtime\python.exe" -B -X utf8 selftest.py
if errorlevel 1 goto :problem
if "%~1"=="" pause
exit /b 0
:problem
echo TEST FAILED
if "%~1"=="" pause
exit /b 1
