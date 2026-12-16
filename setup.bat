@echo off
REM Create .\venv and install requirements.txt.
REM CPU PyTorch by default. For CUDA, set TORCH_INDEX first, for example:
REM   set TORCH_INDEX=https://download.pytorch.org/whl/cu124
REM   setup.bat

setlocal
cd /d "%~dp0"

python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not on PATH.
    exit /b 1
)

for /f "tokens=2" %%v in ('python --version 2^>^&1') do set PYTHON_VERSION=%%v
echo Found Python %PYTHON_VERSION%

for /f "tokens=1,2 delims=." %%a in ("%PYTHON_VERSION%") do (
    set PYTHON_MAJOR=%%a
    set PYTHON_MINOR=%%b
)
if %PYTHON_MAJOR% LSS 3 (
    echo Error: Python 3.9 or newer is required.
    exit /b 1
)
if %PYTHON_MAJOR% EQU 3 if %PYTHON_MINOR% LSS 9 (
    echo Error: Python 3.9 or newer is required.
    exit /b 1
)
if %PYTHON_MAJOR% EQU 3 if %PYTHON_MINOR% GEQ 14 (
    echo Warning: Python 3.14 may not have wheels for cvxpy or clarabel yet.
    echo          Python 3.11 or 3.12 is the safer choice if this install starts compiling.
)

if not exist "venv\" (
    echo Creating venv\
    python -m venv venv
    if errorlevel 1 exit /b 1
) else (
    echo Reusing existing venv\
)

set VENV_PYTHON=venv\Scripts\python.exe
if not exist "%VENV_PYTHON%" (
    echo Error: venv was created but venv\Scripts\python.exe is missing.
    exit /b 1
)

echo Upgrading pip
"%VENV_PYTHON%" -m pip install --upgrade pip
if errorlevel 1 exit /b 1

echo Installing requirements.txt
"%VENV_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1

REM After requirements, so a CUDA wheel is not replaced by the PyPI CPU build.
if defined TORCH_INDEX (
    echo Reinstalling PyTorch from %TORCH_INDEX%
    "%VENV_PYTHON%" -m pip install --upgrade --force-reinstall torch torchvision --index-url %TORCH_INDEX%
    if errorlevel 1 exit /b 1
)

echo Checking imports
"%VENV_PYTHON%" -c "import torch, torchvision, numpy, scipy, matplotlib, h5py, pandas, sklearn, cvxpy, clarabel, tqdm, PIL, IPython, qdarts; print('ok', 'torch', torch.__version__)"
if errorlevel 1 exit /b 1

echo.
echo Setup complete.
echo Activate with:  venv\Scripts\activate.bat
echo Then open notebooks\paper_results.ipynb with this venv as the kernel.
exit /b 0
