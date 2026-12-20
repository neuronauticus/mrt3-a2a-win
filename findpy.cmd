@echo off
rem Locate the Python runtime for the launchers and set MRT3_PY.
rem Order: bundled portable runtime, .venv-cu130 (install.cmd), .venv (dev).
set "MRT3_PY="
if exist "%~dp0runtime\python.exe" set "MRT3_PY=%~dp0runtime\python.exe"
if not defined MRT3_PY if exist "%~dp0.venv-cu130\Scripts\python.exe" set "MRT3_PY=%~dp0.venv-cu130\Scripts\python.exe"
if not defined MRT3_PY if exist "%~dp0.venv\Scripts\python.exe" set "MRT3_PY=%~dp0.venv\Scripts\python.exe"
exit /b 0
