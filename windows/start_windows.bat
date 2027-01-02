@echo off
setlocal
cd /d "%~dp0.."
set "ISLAND_EXE=%~dp0yu-island\target\release\yu-island.exe"
if exist "%ISLAND_EXE%" (
    start "" "%ISLAND_EXE%" %*
    exit /b 0
)
echo [yu-control] Release binary not found: %ISLAND_EXE%
echo Build first with: cargo build --release --manifest-path windows\yu-island\Cargo.toml
exit /b 1
