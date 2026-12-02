@echo off
rem One-time setup: makes a private Python environment in this folder and installs what Pitch Trace needs.
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
    echo Python is not installed. Get Python 3.14 from https://www.python.org/downloads/
    echo During install, tick "Add python.exe to PATH". Then run Setup.bat again.
    pause
    exit /b 1
)
if not exist .venv (
    echo Creating the Python environment...
    py -3.14 -m venv .venv || py -3 -m venv .venv
)
echo Installing packages (about 1 GB download, can take several minutes)...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Install failed. Scroll up for the error.
    pause
    exit /b 1
)
echo.
echo Done. Double-click Live.bat to start. Wear headphones.
pause
