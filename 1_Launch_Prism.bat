@echo off
cd /d "%~dp0"
echo ==================================================================
echo PRISM AI 1.0 - MULTIMODAL AFFECTIVE ^& PSYCHOLOGICAL STUDIO
echo ==================================================================
echo LOCAL HOST : http://localhost:8090
echo Press Ctrl+C in this window to stop the server.
echo ==================================================================
start "" "http://localhost:8090"
python server.py
pause
