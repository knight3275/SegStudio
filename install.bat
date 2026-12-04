@echo off
setlocal
REM 安装依赖：install.bat cuda | cpu [realsense]
cd /d "%~dp0"

set EXTRA=
if /i "%1"=="cpu" set EXTRA=cpu
if /i "%1"=="cuda" set EXTRA=cuda
if "%EXTRA%"=="" (
  echo Usage: install.bat ^<cpu^|cuda^> [realsense]
  echo   install.bat cuda              NVIDIA GPU ^(CUDA 12.8^)
  echo   install.bat cpu               CPU only
  echo   install.bat cuda realsense    also install RealSense support
  pause
  exit /b 2
)

where uv >nul 2>nul
if errorlevel 1 (
  echo [SegStudio] uv not found.
  echo Install uv: https://docs.astral.sh/uv/getting-started/installation/
  pause
  exit /b 1
)

set REALSENSE=
if /i "%2"=="realsense" set REALSENSE=--extra realsense
uv sync --extra %EXTRA% %REALSENSE%
if errorlevel 1 (
  echo [SegStudio] dependency install failed.
  pause
  exit /b 1
)

echo [SegStudio] installed: %EXTRA%%REALSENSE%
echo Start with: run.bat
pause
