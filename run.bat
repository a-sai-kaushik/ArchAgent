@echo off
title ArchAgent - Offline Floor Plan Studio
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
    echo ERROR: .venv not found. Please check setup first.
    pause
    exit /b 1
)
echo Starting ArchAgent locally on http://localhost:8501 ...
.venv\Scripts\streamlit.exe run src\archagent\app.py
pause
