@echo off
title English Studio
cd /d "%~dp0"
venv\Scripts\python.exe run_local.py
if errorlevel 1 pause
