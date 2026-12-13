w@echo off
cd /d "%~dp0"
echo ==========================================
echo Pneumonia Detection - Windows Setup
echo ==========================================
where py >nul 2>nul
if errorlevel 1 (
  echo Python Launcher was not found. Install Python 3.10 or 3.11 and try again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv
  if errorlevel 1 (
    echo Python 3.11 was not found. Trying Python 3.10...
    py -3.10 -m venv .venv
  )
)
if not exist ".venv\Scripts\python.exe" (
  echo Could not create virtual environment. Check your Python installation.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo Installation failed. Read the error above.
  pause
  exit /b 1
)
echo Setup completed. In VS Code select interpreter: .venv\Scripts\python.exe
pause
