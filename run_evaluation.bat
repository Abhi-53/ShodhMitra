@echo off
REM Runs the internal end-to-end evaluation (no internet or API key needed).
REM Results: evaluation_output\evaluation_checklist.md and sample reports.
cd /d "%~dp0"
if not exist .venv (echo Run setup.bat first. & pause & exit /b 1)
call .venv\Scripts\activate.bat
python tests\e2e\run_review.py evaluation_output
pause
