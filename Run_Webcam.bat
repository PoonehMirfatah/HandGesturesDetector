
@echo off
setlocal

pushd "%~dp0"
if errorlevel 1 (
    echo Could not open the project folder.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Project Python was not found at .venv\Scripts\python.exe.
    popd
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m hand_gestures demo %*
set "demo_exit=%errorlevel%"
popd

if not "%demo_exit%"=="0" pause
exit /b %demo_exit%
