@echo off
setlocal
cd /d "%~dp0.."
set "ISLAND_EXE=%~dp0yu-island\target\release\yu-island.exe"
if exist "%ISLAND_EXE%" (
    start "" "%ISLAND_EXE%" %*
    exit /b 0
)
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "windows\launch_miniskydive.py" %*
) else (
    python "windows\launch_miniskydive.py" %*
)
