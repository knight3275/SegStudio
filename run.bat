@echo off
setlocal
REM One-click start (Windows): run server and open browser.
REM Prefer the segstudio conda environment over system Python.
cd /d "%~dp0"

set "CONDA_PY=%USERPROFILE%\miniconda3\envs\segstudio\python.exe"
if exist "%CONDA_PY%" goto use_env

where conda >nul 2>nul
if errorlevel 1 goto use_system

call conda activate segstudio
python app.py %* --open
goto done

:use_env
"%CONDA_PY%" app.py %* --open
goto done

:use_system
python app.py %* --open

:done
if not errorlevel 1 goto pause_end
echo.
echo Failed to start. Make sure the segstudio environment exists:
echo   conda activate segstudio
echo   pip install -r requirements.txt
:pause_end
pause
