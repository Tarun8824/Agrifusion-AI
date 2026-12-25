@echo off
cd /d "%~dp0"
echo =======================================================
echo AgriFusionAI: Launching Web Application
echo =======================================================
".venv\Scripts\python.exe" run_app.py %*
pause
