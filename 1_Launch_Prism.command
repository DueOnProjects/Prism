#!/bin/bash
# -----------------------------------------------------------------------------
# PRISM v3.0: 60 FPS MULTIMODAL AFFECTIVE STUDIO
# Local Terminal Launcher (100% Offline, No Internet / Wi-Fi Required)
# -----------------------------------------------------------------------------
export PATH="/Library/Frameworks/Python.framework/Versions/3.14/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:$PATH"

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR" || exit 1

clear
echo "=================================================================="
echo "PRISM v3.0 — MULTIMODAL AFFECTIVE & PSYCHOLOGICAL STUDIO"
echo "=================================================================="
echo "✅ LOCAL HOST     : http://localhost:8090"
echo "📶 NETWORK STATUS : 100% OFFLINE (ZERO WI-FI / INTERNET REQUIRED)"
echo "🔒 EDGE PRIVACY   : 100% RAM-only Inference (No video storage)"
echo "🎓 CBSE AI CODE   : Subject Code 843 Capstone Practical Project"
echo "=================================================================="
echo ""
echo "⚡ Checking port 8090 status..."

# Clean up any lingering process on port 8090
if lsof -Pi :8090 -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "🔄 Freeing existing port 8090 process..."
    lsof -ti :8090 | xargs kill -9 >/dev/null 2>&1
    sleep 0.5
fi

echo "🚀 Starting dedicated local HTTP server..."
python3 server.py &
SERVER_PID=$!

# Wait for server to be responsive
for i in {1..20}; do
    if lsof -Pi :8090 -sTCP:LISTEN -t >/dev/null 2>&1; then
        break
    fi
    sleep 0.1
done

echo "🌐 Opening Studio in default browser..."
sleep 0.8
open "http://localhost:8090"

echo ""
echo "=================================================================="
echo "PRISM STUDIO IS LIVE & CONNECTED!"
echo "📡 URL: http://localhost:8090"
echo "⚡ Live server requests will stream below."
echo "💡 To stop the server when finished, press Ctrl+C or close this window."
echo "=================================================================="
echo ""

# Keep server alive in foreground of this Terminal window
wait $SERVER_PID
