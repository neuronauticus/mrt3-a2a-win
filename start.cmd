@echo off
rem Start the MRT3 A2A window (audio devices, Start/Stop, status).
setlocal
cd /d "%~dp0"
call "%~dp0findpy.cmd"
if not defined MRT3_PY goto :nopython
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
"%MRT3_PY%" -m host.gui %*
exit /b %errorlevel%
:nopython
echo Python runtime not found. Run install.cmd first.
exit /b 1
