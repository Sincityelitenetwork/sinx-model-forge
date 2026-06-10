@echo off
title SinX Model Forge
echo ============================================
echo  SinX Model Forge - Launcher
echo ============================================
echo.

:: Check for Python
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found. Please install Python 3.10+ and add it to PATH.
    pause
    exit /b 1
)

:: Show Python version
for /f "tokens=*" %%i in ('python --version 2^>^&1') do echo Found: %%i
echo.

:: Create venv if it doesn't exist
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo Virtual environment created.
    echo.

    :: Activate venv
    call venv\Scripts\activate.bat

    :: Upgrade pip
    echo Upgrading pip...
    python -m pip install --upgrade pip
    echo.

    :: Install PyTorch with CUDA
    echo Installing PyTorch with CUDA 12.8 support...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    if %errorlevel% neq 0 (
        echo [WARNING] CUDA 12.8 install failed, trying CUDA 12.6...
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
        if %errorlevel% neq 0 (
            echo [WARNING] CUDA install failed, falling back to CPU-only PyTorch...
            pip install torch torchvision
        )
    )
    echo.

    :: Install remaining dependencies
    echo Installing remaining dependencies...
    pip install ultralytics PyQt5 opencv-python numpy Pillow matplotlib pandas pyyaml psutil scipy onnx onnxruntime tqdm requests coloredlogs py-cpuinfo
    echo.

    :: Verify installation
    echo ============================================
    echo  Verifying installation...
    echo ============================================
    python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
    python -c "import ultralytics; print(f'Ultralytics {ultralytics.__version__}')"
    python -c "from PyQt5 import QtWidgets; print('PyQt5 OK')"
    echo.
    echo ============================================
    echo  Setup complete! Launching application...
    echo ============================================
    echo.
) else (
    :: Activate existing venv
    call venv\Scripts\activate.bat

    :: Ensure ultralytics is installed
    python -c "import ultralytics" >nul 2>&1
    if %errorlevel% neq 0 (
        echo Ultralytics not found, installing...
        pip install ultralytics
    )
    python -c "import ultralytics; print(f'Ultralytics {ultralytics.__version__}')"
    echo.
)

:: Launch the application
python sinxmodelforge.py
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Application exited with an error.
    pause
    exit /b 1
)
