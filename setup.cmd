@echo off
rem Download and verify the model files: two weights (4.9 GB) and the
rem MusicCoCa style prompt encoder (0.6 GB) into weights\.
setlocal
cd /d "%~dp0"
call "%~dp0findpy.cmd"
if not defined MRT3_PY goto :nopython
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
"%MRT3_PY%" -m host.setup %*
exit /b %errorlevel%
:nopython
echo Python runtime not found. Run install.cmd first.
exit /b 1
