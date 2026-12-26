@echo off
setlocal
cd /d "%~dp0.."
set "EXE=%~dp0yu-island\target\release\yu-island.exe"
if not exist "%EXE%" (
    echo [yu-control] Release binary not found: %EXE%
    pause
    exit /b 1
)
start "" "%EXE%" %*
