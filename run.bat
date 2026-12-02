@echo off
rem Run the UI with the Python in .venv (ASCII only on purpose: cmd reads .bat with the OEM code page)
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto novenv
".venv\Scripts\python.exe" app.py %*
exit /b %errorlevel%
:novenv
echo [ERROR] .venv not found. Run these first:
echo   python -m venv .venv
echo   .venv\Scripts\pip install -r requirements.txt
exit /b 1
