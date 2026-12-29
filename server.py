import csv
from datetime import datetime
import http.server
import json
import os
import sys
import threading

import analytics

PORT = int(os.environ.get("PRISM_PORT", "8090"))
DIRECTORY = os.path.dirname(os.path.abspath(__file__))
INDEX_FILE = os.path.join(DIRECTORY, "index.html")
def _resolve_pilot_csv() -> str:
    if os.environ.get("VERCEL") or not os.access(DIRECTORY, os.W_OK):
        return os.path.join("/tmp", "collected_pilot_data.csv")
    return os.path.join(DIRECTORY, "collected_pilot_data.csv")


PILOT_CSV = _resolve_pilot_csv()
PILOT_FIELDNAMES = [
    "timestamp", "study_minutes", "perclos_pct", "head_tilt_deg",
    "yawn_count", "microsleep_count", "cervical_load_kg",
    "on_task_pct", "self_fatigue_rating",
]


def get_studio_html() -> str:
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Prism Studio</h1>"


class ThreadingStudioServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class StudioHTTPHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def _send_json(self, status_code: int, payload: dict) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> dict:
        content_length = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
        return json.loads(raw_body.decode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        if self.path == "/api/analyze":
            try:
                payload = self._read_json_body()
                result = analytics.diagnose_session_condition(payload)
                self._send_json(200, result)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if self.path == "/api/feedback":
            try:
                payload = self._read_json_body()
                file_exists = os.path.exists(PILOT_CSV)
                row = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "study_minutes": round(float(payload.get("study_minutes", 0)), 2),
                    "perclos_pct": round(float(payload.get("perclos_pct", 0)), 2),
                    "head_tilt_deg": round(float(payload.get("head_tilt_deg", 0)), 2),
                    "yawn_count": int(payload.get("yawn_count", 0)),
                    "microsleep_count": int(payload.get("microsleep_count", 0)),
                    "cervical_load_kg": round(float(payload.get("cervical_load_kg", 5.0)), 2),
                    "on_task_pct": round(float(payload.get("on_task_pct", 100.0)), 1),
                    "self_fatigue_rating": int(payload.get("self_fatigue_rating", 3)),
                }
                with open(PILOT_CSV, "a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=PILOT_FIELDNAMES)
                    if not file_exists:
                        writer.writeheader()
                    writer.writerow(row)
                with open(PILOT_CSV, "r", encoding="utf-8") as f:
                    total_rows = max(0, sum(1 for _ in f) - 1)
                self._send_json(200, {
                    "status": "saved",
                    "total_rows": total_rows,
                    "file": "collected_pilot_data.csv",
                })
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        self.send_error(404, "Endpoint not found")

    def do_GET(self):
        if self.path == "/api/health":
            self._send_json(200, {"status": "ok", "service": "prism-studio", "version": "3.0.0"})
            return

        if self.path in ("/", "/index.html"):
            encoded = get_studio_html().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return

        super().do_GET()

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        super().end_headers()

    def guess_type(self, path):
        if path.endswith(".js") or path.endswith(".mjs"):
            return "application/javascript"
        if path.endswith(".wasm"):
            return "application/wasm"
        return super().guess_type(path)

    def log_message(self, format, *args):
        sys.stdout.write("%s - - [%s] %s\n" % (self.client_address[0], self.log_date_time_string(), format % args))


# Vercel Python entrypoint
handler = StudioHTTPHandler


def start_server(port: int = PORT):
    # Pre-warm the ML model in the background so /api/analyze responds instantly
    threading.Thread(target=analytics._get_cached_model, daemon=True).start()
    with ThreadingStudioServer(("0.0.0.0", port), StudioHTTPHandler) as httpd:
        print("=" * 70)
        print("PRISM — MULTIMODAL AFFECTIVE & PSYCHOLOGICAL STUDIO v3.0")
        print("=" * 70)
        print(f"Local Server Running at: http://localhost:{port}")
        print(f"Serving Directory:       {DIRECTORY}")
        print("Press Ctrl+C to stop the studio server.")
        print("=" * 70)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down server...")


if __name__ == "__main__":
    start_server()
