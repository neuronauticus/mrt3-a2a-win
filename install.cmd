@echo off
rem Create .venv-cu130 next to the project and install the pinned packages.
setlocal
cd /d "%~dp0"
if exist ".venv-cu130\Scripts\python.exe" goto :install

set "PY="
py -3.10 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PY=py -3.10"
if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not defined PY goto :nopython
echo [install] Creating virtual environment .venv-cu130 ...
%PY% -m venv .venv-cu130
if errorlevel 1 goto :failvenv

:install
echo [install] Installing pinned packages from requirements-cu130.txt ...
".venv-cu130\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failpip
".venv-cu130\Scripts\python.exe" -m pip install -r requirements-cu130.txt
if errorlevel 1 goto :failpip
echo [install] Installing optional style prompt packages from requirements-prompt.txt ...
".venv-cu130\Scripts\python.exe" -m pip install -r requirements-prompt.txt
if errorlevel 1 echo [install] Warning: style prompt packages failed to install; the app still runs without the prompt field.
echo [install] Done. Next: setup.cmd to download model files, then doctor.cmd and start.cmd
exit /b 0

:nopython
echo [install] Python 3.10 was not found. Install Python 3.10 x64 from python.org and run install.cmd again.
exit /b 1
:failvenv
echo [install] Failed to create the virtual environment .venv-cu130.
exit /b 1
:failpip
echo [install] Package installation failed. See the pip output above.
exit /b 1
