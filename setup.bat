@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   ControllableTalkNet 2.0 - Windows Installer (uv)
echo ============================================================

where uv >nul 2>nul
if errorlevel 1 (
    echo [!] uv not found. Installing uv...
    powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

set "BACKEND=%~1"
if "%BACKEND%"=="" (
    echo Auto-detecting GPU...
    powershell -NoProfile -Command "$g = (Get-CimInstance Win32_VideoController | ForEach-Object Name) -join ' '; if ($g -match 'NVIDIA') { exit 10 } elseif ($g -match 'Intel.*Arc|Intel.*Graphics') { exit 20 } elseif ($g -match 'AMD|Radeon') { exit 30 } else { exit 40 }"
    set "RC=!errorlevel!"
    if "!RC!"=="10" set "BACKEND=--nvidia"
    if "!RC!"=="20" set "BACKEND=--intel"
    if "!RC!"=="30" set "BACKEND=--directml"
    if "!RC!"=="40" set "BACKEND=--cpu"
)

echo Selected backend: %BACKEND%
echo Creating Python 3.12 virtual environment...
uv venv --python 3.12 --clear

if /I "%BACKEND%"=="--intel" (
    echo Installing PyTorch Intel XPU wheels (Intel Arc / Core Ultra 200V)...
    uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/xpu
    uv pip install -e ".[onnx]"
) else if /I "%BACKEND%"=="--nvidia" (
    echo Installing PyTorch CUDA 12.8 wheels (NVIDIA RTX 20/30/40/50)...
    uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    uv pip install -e ".[onnx]"
) else if /I "%BACKEND%"=="--directml" (
    echo Installing PyTorch CPU + ONNX Runtime DirectML (AMD / Intel DX12)...
    uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    uv pip install -e ".[directml]"
) else (
    echo Installing PyTorch CPU wheels...
    uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
    uv pip install -e ".[onnx]"
)

echo.
echo Setup complete! Run run.bat to start ControllableTalkNet 2.0.
echo Usage overrides: setup.bat --intel ^| --nvidia ^| --directml ^| --cpu
endlocal
