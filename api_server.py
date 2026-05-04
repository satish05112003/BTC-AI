import json
import csv
import pandas as pd
import os
import time
import threading
import requests as req
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from pathlib import Path
import pytz

# Auth system
from auth import verify_key, validate_token, validate_direct_key, active_token_count

# ─── Ensure runtime directories exist ────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

# ─── Live Binance price (background thread) ──────────────────────────────────
_live_price = 0.0
_live_ts = 0

def _price_updater():
    """Continuously fetch BTC price from Binance every 300ms."""
    global _live_price, _live_ts
    while True:
        try:
            r = req.get(
                "https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT",
                timeout=2
            )
            if r.status_code == 200:
                data = r.json()
                _live_price = float(data["price"])
                _live_ts = int(time.time() * 1000)
        except:
            pass
        time.sleep(0.1)

# Start price updater daemon
threading.Thread(target=_price_updater, daemon=True).start()

class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    """Handle each request in a separate thread — prevents slow requests blocking others."""
    daemon_threads = True

class RequestHandler(BaseHTTPRequestHandler):
    def _set_headers(self):
        self.send_response(200)
        self.send_header('Content-type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-Requested-With, Authorization')
        self.end_headers()

    # ── Auth helpers ──────────────────────────────────────────────────────────

    def _get_token(self) -> str | None:
        """Extract Bearer token from the Authorization header. Returns None if missing/malformed."""
        auth = self.headers.get('Authorization', '')
        if auth.startswith('Bearer '):
            token = auth[len('Bearer '):].strip()
            return token if token else None
        return None

    def _require_auth(self) -> bool:
        """
        Validate the request token or direct key.
        Writes the error response and returns False when auth fails.
        Returns True when the auth is valid — caller may proceed.
        """
        auth_value = self._get_token()
        if auth_value is None:
            self._send_json({"status": "ERROR", "message": "missing token or key"}, 401)
            return False
            
        if auth_value.startswith("BTC-"):
            session = validate_direct_key(auth_value)
        else:
            session = validate_token(auth_value)
            
        if session is None:
            self._send_json({"status": "ERROR", "message": "invalid token or key"}, 403)
            return False
        return True

    # ── JSON helpers ──────────────────────────────────────────────────────────

    def _send_json(self, data: dict, status: int = 200) -> None:
        """Serialize `data` to JSON and send with correct headers."""
        body = json.dumps(data).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict | None:
        """Read and parse the request body as JSON. Returns None on error."""
        try:
            length = int(self.headers.get('Content-Length', 0))
            raw = self.rfile.read(length)
            return json.loads(raw.decode('utf-8'))
        except (ValueError, UnicodeDecodeError):
            return None

    def read_last_signal(self, model_name):
        path = f"logs/{model_name}_signals.csv"
        if not os.path.exists(path): return None
        try:
            with open(path, "r", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                rows = [row for row in reader if any(row.values())]  # Ignore blank lines
                if not rows: return None
                last = rows[-1]
                print(f"LATEST SIGNAL FROM CSV ({model_name}):", last)
                return last
        except Exception as e:
            print("Error reading CSV:", e)
            return None

    def calc_stats(self, model_name):
        path = f"logs/{model_name}_signals.csv"
        if not os.path.exists(path):
            return {"win_rate": 0, "today_win_rate": 0, "valid": 0, "skipped": 0, "total": 0}
        try:
            df = pd.read_csv(path)
            
            if "counted_for_accuracy" in df.columns:
                valid_df = df[df["counted_for_accuracy"].astype(str) == "True"]
            else:
                valid_df = df
                
            skipped = len(df) - len(valid_df)
            total = len(df)
            valid = len(valid_df)
            
            wins = len(valid_df[valid_df['result'] == 'WIN'])
            losses = len(valid_df[valid_df['result'] == 'LOSS'])
            win_rate = int((wins / (wins + losses) * 100)) if (wins + losses) > 0 else 0
            
            # Today stats
            df['dt'] = pd.to_datetime(df['timestamp_ist'], errors='coerce')
            today = pd.Timestamp.now(tz='Asia/Kolkata').date()
            today_df = df[df['dt'].dt.date == today]
            
            if "counted_for_accuracy" in today_df.columns:
                t_valid_df = today_df[today_df["counted_for_accuracy"].astype(str) == "True"]
            else:
                t_valid_df = today_df
                
            t_wins = len(t_valid_df[t_valid_df['result'] == 'WIN'])
            t_losses = len(t_valid_df[t_valid_df['result'] == 'LOSS'])
            t_win_rate = int((t_wins / (t_wins + t_losses) * 100)) if (t_wins + t_losses) > 0 else 0
            
            return {"win_rate": win_rate, "today_win_rate": t_win_rate, "valid": valid, "skipped": skipped, "total": total}
        except:
            return {"win_rate": 0, "today_win_rate": 0, "valid": 0, "skipped": 0, "total": 0}

    # ── POST routes ───────────────────────────────────────────────────────────

    def do_POST(self):
        if self.path == '/auth/verify-key':
            body = self._read_json_body()
            if body is None:
                self._send_json({"status": "ERROR", "error": "invalid JSON body"}, 400)
                return

            key_str   = body.get("key", "").strip()
            device_id = body.get("device_id", "").strip()

            if not key_str or not device_id:
                self._send_json(
                    {"status": "ERROR", "error": "key and device_id are required"},
                    400
                )
                return

            success, message, token = verify_key(key_str, device_id)

            if success:
                self._send_json({"status": "OK", "token": token})
            else:
                # Map message to appropriate HTTP status
                status_map = {
                    "invalid key":                    404,
                    "key disabled":                   403,
                    "key expired":                    403,
                    "key already used on another device": 403,
                }
                http_status = status_map.get(message, 400)
                self._send_json({"status": "ERROR", "error": message}, http_status)
        else:
            self._send_json({"status": "ERROR", "error": "not found"}, 404)

    # ── GET routes ────────────────────────────────────────────────────────────

    def do_GET(self):
        if self.path == '/signal':
            if not self._require_auth():
                return

            m1 = self.read_last_signal("old_model")
            m2 = self.read_last_signal("new_model")

            from datetime import datetime
            import pytz
            
            now_utc = datetime.now(pytz.utc)
            
            # Helper to check if a signal is fresh (< 5 mins old)
            def is_fresh(signal, name=""):
                if not signal or "timestamp_utc" not in signal:
                    return False
                try:
                    sig_time = datetime.fromisoformat(signal["timestamp_utc"])
                    age = now_utc.timestamp() - sig_time.timestamp()
                    print(f"[{name}] Signal age: {age:.1f} seconds")
                    return age < 600
                except Exception as e:
                    print(f"[{name}] Freshness check error: {e}")
                    return False

            if m1 and not is_fresh(m1, "M1"):
                m1 = None
            if m2 and not is_fresh(m2, "M2"):
                m2 = None

            if not m1 and not m2:
                self._send_json({"status": "NO_DATA"})
                return
                
            m1_stats = self.calc_stats("old_model") if m1 else None
            m2_stats = self.calc_stats("new_model") if m2 else None
            
            base = m1 if m1 else m2
            
            m1_dir = m1.get("direction", "UNKNOWN") if m1 else "UNKNOWN"
            m2_dir = m2.get("direction", "UNKNOWN") if m2 else "UNKNOWN"
            
            m1_conf = float(m1.get("confidence", 0)) if m1 else 0
            m2_conf = float(m2.get("confidence", 0)) if m2 else 0
            
            action = "WAIT"
            if m1_dir == m2_dir and m1_dir != "UNKNOWN":
                action = "BUY"
                if m1_conf < 0.55 or m2_conf < 0.55:
                    action = "SKIP"
            else:
                action = "SKIP (DISAGREE)"
                
            risk = "LOW" if action == "BUY" and (m1_conf > 0.7 or m2_conf > 0.7) else "MEDIUM"
            if m1_dir != m2_dir:
                risk = "HIGH"
                
            price = float(base.get("price", 0))
            entry_price = price
                
            data = {
                "status": "OK",
                "timestamp": base.get("timestamp_ist", ""),
                "price": price,
                "window": "Latest",
                "m1": {
                    "name": "MODEL_AUC_0.8886 (OLD)",
                    "direction": m1_dir,
                    "confidence": m1_conf,
                    "prob_up": float(m1.get("prob_up", 0)) if m1 else 0,
                    "prob_down": float(m1.get("prob_down", 0)) if m1 else 0,
                    "win_rate": m1_stats["win_rate"],
                    "today_win_rate": m1_stats["today_win_rate"],
                    "valid": m1_stats["valid"],
                    "skipped": m1_stats["skipped"],
                    "total": m1_stats["total"]
                } if m1 else None,
                "m2": {
                    "name": "MODEL_AUC_0.9054 (NEW)",
                    "direction": m2_dir,
                    "confidence": m2_conf,
                    "prob_up": float(m2.get("prob_up", 0)) if m2 else 0,
                    "prob_down": float(m2.get("prob_down", 0)) if m2 else 0,
                    "win_rate": m2_stats["win_rate"],
                    "today_win_rate": m2_stats["today_win_rate"],
                    "valid": m2_stats["valid"],
                    "skipped": m2_stats["skipped"],
                    "total": m2_stats["total"]
                } if m2 else None,
                "entry_price": entry_price,
                "action": action,
                "risk": risk
            }
            
            # Write to latest_signal.json for other consumers
            os.makedirs("data", exist_ok=True)
            with open("data/latest_signal.json", "w") as f:
                json.dump(data, f)
                
            print("Serving signal:", data)

            self._send_json(data)

        elif self.path == '/price':
            if not self._require_auth():
                return
            self._send_json({
                "price": _live_price,
                "ts": _live_ts
            })

        else:
            self._send_json({"status": "ERROR", "error": "not found"}, 404)

def run(server_class=ThreadingHTTPServer, handler_class=RequestHandler):
    port = int(os.environ.get("PORT", 8000))
    server_address = ("0.0.0.0", port)
    httpd = server_class(server_address, handler_class)
    print(f"API running on port {port}")
    httpd.serve_forever()

if __name__ == "__main__":
    run()
