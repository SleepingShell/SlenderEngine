@echo off
rem Backwards-compatible shortcut -> launches SETUP.bat for Qwen3.6-35B-A3B.
call "%~dp0SETUP.bat" --model qwen36 %*
