@echo off
setlocal enableextensions
cd /d "%~dp0"
title Pancake Live - Setup
echo(
echo ============================================================
echo   PANCAKE LIVE  -  Local environment setup (one time only)
echo ============================================================
echo(

REM ---- 1) find a Python interpreter ---------------------------------------
set "PYLAUNCH="
py -3.12 -c "import sys" >nul 2>nul && set "PYLAUNCH=py -3.12"
if not defined PYLAUNCH ( py -3.11 -c "import sys" >nul 2>nul && set "PYLAUNCH=py -3.11" )
if not defined PYLAUNCH ( py -3.13 -c "import sys" >nul 2>nul && set "PYLAUNCH=py -3.13" )
if not defined PYLAUNCH ( py -3.10 -c "import sys" >nul 2>nul && set "PYLAUNCH=py -3.10" )
if not defined PYLAUNCH ( py -3 -c "import sys" >nul 2>nul && set "PYLAUNCH=py -3" )
if not defined PYLAUNCH ( where python >nul 2>nul && set "PYLAUNCH=python" )
if not defined PYLAUNCH (
    echo [ERROR] Python was not found on this system.
    echo   Install Python 3.10 - 3.13 from: https://www.python.org/downloads/
    echo   IMPORTANT: during installation, tick "Add python.exe to PATH".
    echo(
    pause
    exit /b 1
)
echo Python interpreter: %PYLAUNCH%
echo(

REM ---- 2) create the local virtual environment .venv ---------------------
if not exist ".venv\Scripts\python.exe" (
    echo Creating the local virtual environment  .venv  ...
    %PYLAUNCH% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create the virtual environment.
        pause
        exit /b 1
    )
)
set "VENVPY=.venv\Scripts\python.exe"

REM ---- 3) up-to-date pip --------------------------------------------------
echo Upgrading pip / wheel / setuptools ...
"%VENVPY%" -m pip install --upgrade pip wheel setuptools
if errorlevel 1 (
    echo [ERROR] Failed to upgrade pip.
    pause
    exit /b 1
)
echo(

REM ---- 4) dependencies (PyTorch CUDA 12.8 + YOLO + PySide6) --------------
echo Installing the dependencies.
echo The first run downloads about 3 GB: this can take several minutes.
echo PyTorch cu128 works on any NVIDIA GPU (from GTX 10xx to RTX 50xx).
echo(
"%VENVPY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo(
    echo [ERROR] Failed to install the dependencies.
    echo Check your internet connection and run setup.bat again.
    pause
    exit /b 1
)
echo(

REM ---- 5) final check -----------------------------------------------------
echo Checking the installation ...
"%VENVPY%" -c "import torch,PySide6,cv2,ultralytics,numpy,yaml;print('  torch ',torch.__version__);print('  CUDA available:',torch.cuda.is_available());print('  GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU (no NVIDIA GPU detected)')"
echo(
echo ============================================================
echo   Setup COMPLETE.
echo   Start the app by double-clicking:  run_pancake_live.bat
echo ============================================================
echo(
pause
endlocal
