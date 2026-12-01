@echo off
setlocal
cd /d "%~dp0"
title Pancake Live

REM If the environment does not exist yet, run the setup first.
if not exist ".venv\Scripts\python.exe" (
    echo Environment not found: running setup.bat first ...
    echo(
    call setup.bat
)

".venv\Scripts\python.exe" app.py %*
if errorlevel 1 (
    echo(
    echo The app exited with an error. See the message above.
    pause
)
endlocal
