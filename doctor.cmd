@echo off
rem Pre-flight check: GPU, CUDA, int4 op, weights, WASAPI endpoints.
setlocal
cd /d "%~dp0"
call "%~dp0findpy.cmd"
if not defined MRT3_PY goto :nopython
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
"%MRT3_PY%" -m host.doctor %*
exit /b %errorlevel%
:nopython
echo Python runtime not found. Run install.cmd first.
exit /b 1
