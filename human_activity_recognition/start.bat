@echo off
rem Starts the HUMAN AI website. Options: --share (same Wi-Fi), --public (behind https), --port N, --no-browser
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"

if exist "%PY%" goto packages
set "BASE="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1 && set "BASE=py -3"
if not defined BASE python -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1 && set "BASE=python"
if not defined BASE (
  echo   ERROR: Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/
  goto failed
)
echo   First start: creating the Python environment ...
%BASE% -m venv --clear .venv || goto failed

:packages
copy /b requirements.txt + webapp\requirements.txt "%TEMP%\har_packages.txt" >nul
fc /b "%TEMP%\har_packages.txt" .venv\.har_packages >nul 2>&1 && goto model
echo   Checking Python packages, the first time this takes a few minutes ...
"%PY%" -m pip install -q --disable-pip-version-check -r requirements.txt -r webapp\requirements.txt || (
  echo   ERROR: Packages could not be installed. Check the internet connection.
  goto failed
)
copy /y "%TEMP%\har_packages.txt" .venv\.har_packages >nul

:model
if not exist experiments\checkpoints\*.pt (
  echo   ERROR: No trained model in experiments\checkpoints. On the original computer run webapp/make_package.py and use the package it creates.
  goto failed
)
if not exist data\processed\flow_features.csv (
  echo   ERROR: data\processed is incomplete. On the original computer run webapp/make_package.py and use the package it creates.
  goto failed
)
if exist webapp\frontend\dist\index.html goto run
where npm >nul 2>&1 || (
  echo   ERROR: The built website is missing and Node.js was not found. Install it from https://nodejs.org
  goto failed
)
echo   Building the website ...
pushd webapp\frontend
call npm ci --silent && call npm run build --silent
if errorlevel 1 ( popd & goto failed )
popd

:run
"%PY%" webapp\launch.py %*
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
pause
exit /b 1
