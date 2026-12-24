@echo off
REM ShodhMitra one-time setup for Windows
cd /d "%~dp0"
python --version >nul 2>&1 || (echo Python is not installed or not on PATH. Install Python 3.10-3.13 from python.org and tick "Add to PATH". & pause & exit /b 1)
python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" || (echo Please use Python 3.10, 3.11, 3.12 or 3.13. & pause & exit /b 1)
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || (echo Install failed. Check your internet connection and try again. & pause & exit /b 1)
if not exist .env copy .env.example .env >nul
echo.
echo Setup finished. Open the .env file, paste your GOOGLE_API_KEY, save it, then double-click run.bat
pause
