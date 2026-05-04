"""
ws_price_server.py
──────────────────
Stable Binance BTC/USDT live price relay.

Architecture:
  Binance wss://stream.binance.com → this server → extension WS clients

Port layout (configurable via env vars WS_PORT / REST_PORT):
  ws://0.0.0.0:8765   ← extension WebSocket client connects here (default)
  http://0.0.0.0:8766 ← REST fallback (debugging only, default)

Design guarantees:
  • connected_clients is a single module-level set, never rebound
  • All mutations use .add() / .discard() / .difference_update() (in-place)
  • Binance listener has nested try/except so a bad message never kills the loop
  • Auto-reconnects to Binance immediately on any disconnect
  • One Binance connection at a time (single coroutine, no duplication)
"""

import asyncio
import json
import os
import time
import threading
import urllib.parse
import websockets
from http.server import HTTPServer, BaseHTTPRequestHandler

# Auth
from auth import validate_token, validate_direct_key

# ─── Constants ───────────────────────────────────────────────────────────────

BINANCE_WS_URL = "wss://stream.binance.com:9443/ws/btcusdt@trade"
LOCAL_WS_PORT  = int(os.environ.get("WS_PORT", 8765))
REST_PORT      = int(os.environ.get("REST_PORT", 8766))

# ─── Shared state (module-level, never rebound) ───────────────────────────────

_clients: set = set()          # all connected extension WS clients
_last_price: float = 0.0
_last_ts: int      = 0

# ─── Helpers ─────────────────────────────────────────────────────────────────

def _make_payload(price: float, ts: int) -> str:
    return json.dumps({"price": price, "ts": ts})


async def _broadcast(payload: str) -> None:
    """Send payload to all clients; remove any that are closed."""
    if not _clients:
        return
    stale = set()
    for client in _clients:
        try:
            await client.send(payload)
        except Exception:
            stale.add(client)
    # In-place removal — never rebind _clients
    _clients.difference_update(stale)

# ─── Binance listener (runs forever, auto-reconnects) ────────────────────────

async def binance_listener() -> None:
    global _last_price, _last_ts

    print("[WS] Binance listener starting…")

    while True:
        try:
            async with websockets.connect(
                BINANCE_WS_URL,
                ping_interval=20,
                ping_timeout=10,
                close_timeout=5,
            ) as ws:
                print("[WS] ✓ Connected to Binance stream")

                async for raw in ws:
                    # ── per-message safety: never let a bad message crash the loop
                    try:
                        msg   = json.loads(raw)
                        price = float(msg["p"])   # last trade price
                        ts    = int(msg["T"])      # trade timestamp ms

                        # Update shared state
                        _last_price = price
                        _last_ts    = ts

                        # Broadcast to all extension clients immediately
                        if _clients:
                            print("Broadcast price:", price)
                        await _broadcast(_make_payload(price, ts))

                    except (KeyError, ValueError, TypeError):
                        # Malformed message — skip silently
                        continue
                    except Exception as inner_err:
                        # Unexpected error in message handling — log, skip
                        print(f"[WS] Message handling error: {inner_err}")
                        continue

        except asyncio.CancelledError:
            print("[WS] Binance listener cancelled.")
            return

        except Exception as conn_err:
            # Connection-level error — log and reconnect immediately
            print(f"[WS] Binance disconnected: {conn_err!r}  → reconnecting…")
            await asyncio.sleep(0.5)   # tiny back-off to avoid hammering

# ─── Extension client handler ────────────────────────────────────────────────

async def client_handler(websocket) -> None:
    """Accept a new extension WS client, verify its token, then keep it registered."""

    # ── Token auth ─────────────────────────────────────────────────────────────
    # Extract token from query string: ws://host:8765?token=<TOKEN>
    raw_path = getattr(websocket, 'request', None)
    path_str = ""
    if raw_path is not None:
        # websockets v12+ exposes .request.path
        path_str = getattr(raw_path, 'path', '') or ''
    else:
        # older websockets: path on the websocket object directly
        path_str = getattr(websocket, 'path', '') or ''

    parsed_url = urllib.parse.urlparse(path_str)
    base_path = parsed_url.path
    print("WS connection path:", base_path)

    if base_path not in ("/", "/ws"):
        await websocket.close(4004, 'invalid path')
        print(f"[WS] Client rejected: invalid path {base_path}")
        return

    qs = urllib.parse.parse_qs(parsed_url.query)
    auth_val = qs.get('key', [None])[0] or qs.get('token', [None])[0]

    if not auth_val:
        await websocket.close(4001, 'missing auth')
        print("[WS] Client rejected: missing auth")
        return

    if auth_val.startswith("BTC-"):
        session = validate_direct_key(auth_val)
    else:
        session = validate_token(auth_val)
        
    if session is None:
        await websocket.close(4003, 'invalid auth')
        print("[WS] Client rejected: invalid auth")
        return

    # ── Auth passed ───────────────────────────────────────────────────────────────
    _clients.add(websocket)
    print("WS client connected")
    print(f"[WS] Client registered (key={session['key'][:12]}...)  total={len(_clients)}")

    # Push current price immediately so the extension doesn't wait for next tick
    if _last_price > 0:
        try:
            await websocket.send(_make_payload(_last_price, _last_ts))
        except Exception:
            pass

    try:
        # Keep the connection alive; we don't expect inbound messages
        async for _ in websocket:
            pass
    except websockets.exceptions.ConnectionClosed:
        pass
    except Exception:
        pass
    finally:
        _clients.discard(websocket)
        print(f"[WS] Extension client disconnected (total: {len(_clients)})")

# ─── REST fallback (port 8766) ────────────────────────────────────────────────

class _PriceHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"price": _last_price, "ts": _last_ts}).encode()
        self.send_response(200)
        self.send_header("Content-Type",  "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass  # silence access logs


def _start_rest_server():
    httpd = HTTPServer(("0.0.0.0", REST_PORT), _PriceHandler)
    print(f"[WS] REST fallback on http://0.0.0.0:{REST_PORT}")
    httpd.serve_forever()

# ─── Entry point ─────────────────────────────────────────────────────────────

async def heartbeat():
    while True:
        print("WS Alive - broadcasting")
        await asyncio.sleep(2)

async def main():
    print(f"[WS] Live price relay starting…")
    
    # Start heartbeat
    asyncio.create_task(heartbeat())

    # REST fallback in a daemon thread (non-blocking)
    threading.Thread(target=_start_rest_server, daemon=True).start()

    # Extension WebSocket server
    async with websockets.serve(client_handler, "0.0.0.0", LOCAL_WS_PORT):
        print(f"WebSocket server started on {LOCAL_WS_PORT}")
        # Binance listener runs forever inside the same event loop
        await binance_listener()


if __name__ == "__main__":
    asyncio.run(main())
