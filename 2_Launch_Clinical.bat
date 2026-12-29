@echo off
cd /d "%~dp0"
echo ==================================================================
echo PRISM AI 1.0 - CLINICAL OBSERVATION ^& CBSE AI SUITE
echo ==================================================================
echo LOCAL HOST : http://localhost:8501
echo Press Ctrl+C in this window to stop the server.
echo ==================================================================
python -m streamlit run app.py --server.port 8501
pause
