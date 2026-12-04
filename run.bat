@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Running setup.bat first...
    call setup.bat
    if errorlevel 1 (
        echo.
        echo [!] Setup failed. See the error above.
        pause
        exit /b 1
    )
)
".venv\Scripts\python.exe" controllable_talknet.py --open-browser %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [!] ControllableTalkNet 2.0 exited with code %EXIT_CODE%.
    echo [!] If a package is missing, run setup.bat to repair the environment.
    pause
    exit /b %EXIT_CODE%
)
endlocal
