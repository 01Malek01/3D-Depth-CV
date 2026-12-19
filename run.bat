@echo off
cd /d "%~dp0"
echo Starting DepthLab...
py -3.9 -m streamlit run app.py
pause
