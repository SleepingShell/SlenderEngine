@echo off
rem SlenderEngine interactive setup wizard for all supported models.
setlocal
set "PYTHONUTF8=1"
title SlenderEngine Setup
cd /d "%~dp0"

if exist "python\python.exe" (
  "python\python.exe" tools\slender_setup.py %*
  goto done
)
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" tools\slender_setup.py %*
  goto done
)
where py >nul 2>nul && (
  py -3 tools\slender_setup.py %*
  goto done
)
where python >nul 2>nul && (
  python tools\slender_setup.py %*
  goto done
)

rem No Python found yet: let START-HERE.bat install Python 3.12 and create .venv first.
call "%~dp0START-HERE.bat" --setup %*
:done
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%
