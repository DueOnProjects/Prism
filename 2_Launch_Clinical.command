#!/bin/bash
# -----------------------------------------------------------------------------
# Prism v3.0 - Launch Streamlit Clinical & CBSE ML Suite (Port 8501)
# -----------------------------------------------------------------------------
export PATH="/Library/Frameworks/Python.framework/Versions/3.14/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR" || exit 1

echo "=================================================================="
echo "PRISM v3.0: CLINICAL OBSERVATION & CBSE AI SUITE"
echo "=================================================================="
echo "Checking Streamlit server status on port 8501..."

if lsof -Pi :8501 -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "⚡ Streamlit is already active on port 8501."
else
    echo "🚀 Starting Streamlit server in background..."
    nohup streamlit run "$DIR/app.py" --server.headless true --server.port 8501 >/dev/null 2>&1 &
    sleep 2
fi

echo "Opening http://localhost:8501 in default browser..."
open "http://localhost:8501"

echo "✅ Running at: http://localhost:8501"
echo "You can close this terminal window at any time."
