@echo off
setlocal enabledelayedexpansion

echo.
echo ================================================
echo   Stable Audio 3 - WebUI Setup (Windows)
echo ================================================
echo.

:: ---- Step 1: Check Python ----
echo [1/6] Checking Python installation...
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Please install Python 3.10+ from https://www.python.org/
    echo         Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

:: Get Python major.minor version robustly
for /f "tokens=*" %%i in ('python -c "import sys; print(sys.version_info.major)"') do set MAJOR=%%i
for /f "tokens=*" %%i in ('python -c "import sys; print(sys.version_info.minor)"') do set MINOR=%%i
for /f "tokens=*" %%i in ('python -c "import sys; print('.'.join(map(str,sys.version_info[:3])))"') do set PYVER=%%i
echo         Found Python %PYVER%

if %MAJOR% lss 3 (
    echo [ERROR] Python 3.10+ required. Found: %PYVER%
    pause
    exit /b 1
)
if %MAJOR%==3 if %MINOR% lss 10 (
    echo [ERROR] Python 3.10+ required. Found: %PYVER%
    pause
    exit /b 1
)

:: ---- Step 2: Detect CUDA ----
echo.
echo [2/6] Checking CUDA availability...
set CUDA_AVAILABLE=0
where nvidia-smi >nul 2>&1
if %errorlevel% equ 0 (
    nvidia-smi >nul 2>&1
    if !errorlevel! equ 0 (
        set CUDA_AVAILABLE=1
        for /f "tokens=*" %%i in ('nvidia-smi --query-gpu=name --format=csv,noheader 2^>nul') do (
            echo         GPU: %%i
        )
    )
)
if %CUDA_AVAILABLE%==0 (
    echo         No CUDA GPU detected. Installing CPU-only PyTorch.
    echo         NOTE: Only "small-music" and "small-sfx" models will work.
)

:: ---- Step 3: Create Virtual Environment ----
echo.
echo [3/6] Creating virtual environment ".venv"...
set VENV_DIR=%~dp0.venv

if exist "%VENV_DIR%" (
    echo         Virtual environment already exists.
    choice /c yn /m "        Recreate it? [Y/N] "
    if errorlevel 2 goto :skip_venv
    rmdir /s /q "%VENV_DIR%"
)

python -m venv "%VENV_DIR%"
if %errorlevel% neq 0 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
)
echo         Virtual environment created.

:skip_venv

:: ---- Step 4: Activate and Upgrade pip ----
echo.
echo [4/6] Activating environment and upgrading pip...
call "%VENV_DIR%\Scripts\activate.bat"
python -m pip install --upgrade pip setuptools wheel --quiet
echo         Done.

:: ---- Step 5: Install PyTorch ----
echo.
echo [5/6] Installing PyTorch (this may take a while)...

if %CUDA_AVAILABLE%==1 (
    echo         Installing PyTorch with CUDA 12.6 support...
    pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu126 --quiet
) else (
    echo         Installing CPU-only PyTorch...
    pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu --quiet
)

if %errorlevel% neq 0 (
    echo [WARNING] Pinned PyTorch version failed. Trying latest...
    if %CUDA_AVAILABLE%==1 (
        pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
    ) else (
        pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    )
    if !errorlevel! neq 0 (
        echo [ERROR] PyTorch installation failed.
        pause
        exit /b 1
    )
)
echo         PyTorch installed.

:: ---- Step 6: Install stable-audio-3 and dependencies ----
echo.
echo [6/6] Installing stable-audio-3 and WebUI dependencies...

:: Install core dependencies (no version pins -- let pip resolve)
echo         Installing core dependencies...
pip install einops einops-exts numpy safetensors tqdm huggingface-hub transformers soundfile --quiet

:: Install UI dependencies
echo         Installing UI dependencies...
pip install gradio matplotlib accelerate sentencepiece --quiet

:: Install stable-audio-3 from GitHub (no-deps since we already installed everything)
echo         Installing stable-audio-3 package from GitHub...
pip install --no-deps git+https://github.com/Stability-AI/stable-audio-3.git --quiet

if %errorlevel% neq 0 (
    echo [WARNING] Direct GitHub install failed. Trying alternative method...
    echo           Cloning repository and installing from local...
    
    :: Check for git
    where git >nul 2>&1
    if !errorlevel! neq 0 (
        echo [ERROR] Git is not installed. Please install Git from https://git-scm.com/
        echo         Then re-run this script.
        pause
        exit /b 1
    )
    
    set CLONE_DIR=%TEMP%\stable-audio-3-clone
    if exist "!CLONE_DIR!" rmdir /s /q "!CLONE_DIR!"
    
    git clone https://github.com/Stability-AI/stable-audio-3.git "!CLONE_DIR!" --depth 1
    if !errorlevel! neq 0 (
        echo [ERROR] Git clone failed.
        pause
        exit /b 1
    )
    
    pushd "!CLONE_DIR!"
    pip install --no-deps -e . --quiet
    popd
)

if %errorlevel% neq 0 (
    echo [ERROR] Failed to install stable-audio-3.
    pause
    exit /b 1
)

:: ---- Verify installation ----
echo.
echo --------------------------------------------------
echo   Verifying installation...
echo --------------------------------------------------

python -c "import torch; print(f'  PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}')"
if %errorlevel% neq 0 (
    echo [ERROR] PyTorch verification failed.
    pause
    exit /b 1
)

python -c "from stable_audio_3 import StableAudioModel; print('  stable-audio-3: OK')"
if %errorlevel% neq 0 (
    echo [ERROR] stable-audio-3 verification failed.
    echo         This may be due to missing dependencies.
    echo         Try running: .venv\Scripts\activate
    echo                      pip install -r https://raw.githubusercontent.com/Stability-AI/stable-audio-3/main/pyproject.toml
    pause
    exit /b 1
)

python -c "import gradio; print(f'  Gradio: {gradio.__version__}')"
if %errorlevel% neq 0 (
    echo [ERROR] Gradio verification failed.
    pause
    exit /b 1
)

echo.
echo ================================================
echo            Setup Complete!
echo --------------------------------------------------
echo   Run the WebUI:
echo     run.bat
echo.
echo   Or manually:
echo     .venv\Scripts\activate
echo     python webui.py
echo ================================================
echo.

pause
