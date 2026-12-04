@echo off
setlocal
REM One-click start (Windows): run the already-installed .venv and open browser.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [SegStudio] .venv not found.
  echo Run install.bat cuda   ^(NVIDIA GPU^)
  echo  or install.bat cpu    ^(CPU only^) first.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" app.py %* --open
pause
