@echo off
setlocal
cd /d "%~dp0\.."

if not exist ".venv\Scripts\pythonw.exe" (
    echo [ERR] 鱼control: virtual environment not found. Run windows\install_windows.bat first.
    exit /b 1
)

start "" ".venv\Scripts\pythonw.exe" "windows\launch_miniskydive.py" %*
exit /b 0
