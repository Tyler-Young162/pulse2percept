@echo off
setlocal
set SCRIPT_DIR=%~dp0
pushd "%SCRIPT_DIR%"
if not exist .venv\Scripts\python.exe (
    echo [ERROR] ??????? .venv\Scripts\python.exe
    echo ??????????: python -m venv .venv ^&^& .\.venv\Scripts\python.exe -m pip install -e .
    pause
    exit /b 1
)
".venv\Scripts\python.exe" "scripts\realtime_prosthesis_sim.py" %*
set EXITCODE=%ERRORLEVEL%
popd
endlocal & set EXITCODE=%EXITCODE%
if not "%EXITCODE%"=="0" (
    echo ???????? %EXITCODE%.
)
pause
exit /b %EXITCODE%
