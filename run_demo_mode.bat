@echo off
REM Starts ShodhMitra with simulated AI answers (no key needed). For trying the interface only.
cd /d "%~dp0"
if not exist .venv (echo Run setup.bat first. & pause & exit /b 1)
call .venv\Scripts\activate.bat
set MOCK_LLM=1
streamlit run app.py
