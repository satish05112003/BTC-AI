"""
auth.py
───────
Authentication logic for the BTC prediction backend.

Responsibilities:
  • Validate an incoming (key, device_id) pair against keys.json
  • Enforce device-binding: first login binds the key; later logins must
    present the same device_id
  • Generate a secure random session token and keep it in memory
  • Expose validate_token() so other routes can check auth later

Token store lives in process memory only — tokens reset on server restart.
That's intentional: users simply re-verify their key to get a fresh token.
"""

import secrets
import threading
from datetime import datetime, timezone

from keys import find_key, update_key

# ── In-memory token store ─────────────────────────────────────────────────────
# Maps token_string → { "key": ..., "device_id": ..., "issued_at": ... }
_token_store: dict[str, dict] = {}
_store_lock = threading.Lock()


# ── Internal helpers ──────────────────────────────────────────────────────────

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_expired(key_data: dict) -> bool:
    """Return True if expires_at is set and is in the past."""
    exp = key_data.get("expires_at")
    if not exp:
        return False
    try:
        exp_dt = datetime.fromisoformat(exp)
        return datetime.now(timezone.utc) > exp_dt
    except (ValueError, TypeError):
        return False   # malformed date → treat as not expired


def _generate_token() -> str:
    """Return a 64-character cryptographically secure hex token."""
    return secrets.token_hex(32)   # 32 bytes → 64 hex chars


# ── Public: verify-key logic ──────────────────────────────────────────────────

def verify_key(key_str: str, device_id: str) -> tuple[bool, str, str | None]:
    """
    Validate a (key, device_id) pair and, on success, issue a session token.

    Returns
    -------
    (success: bool, message: str, token: str | None)

    On success  → (True,  "OK",          "<64-char token>")
    On failure  → (False, "<reason>",    None)
    """
    # ── 1. Look up the key ────────────────────────────────────────────────────
    key_data = find_key(key_str)
    if key_data is None:
        return False, "invalid key", None

    # ── 2. Active check ───────────────────────────────────────────────────────
    if not key_data.get("active", True):
        return False, "key disabled", None

    # ── 3. Expiry check ───────────────────────────────────────────────────────
    if _is_expired(key_data):
        return False, "key expired", None

    # ── 4. Device binding ─────────────────────────────────────────────────────
    if not key_data.get("used", False):
        # First activation — bind to this device
        key_data["used"]      = True
        key_data["device_id"] = device_id
        key_data["last_used"] = _now_iso()
        update_key(key_data)
    else:
        # Already activated — device must match
        if key_data.get("device_id") != device_id:
            return False, "key already used on another device", None
        # Update last_used timestamp on every successful login
        key_data["last_used"] = _now_iso()
        update_key(key_data)

    # ── 5. Issue token ────────────────────────────────────────────────────────
    token = _generate_token()
    with _store_lock:
        _token_store[token] = {
            "key":       key_str,
            "device_id": device_id,
            "issued_at": _now_iso(),
        }

    return True, "OK", token


# ── Public: token validation ──────────────────────────────────────────────────

def validate_token(token: str) -> dict | None:
    """
    Check whether `token` is a valid, live session token.

    Returns the session dict  { key, device_id, issued_at }  on success,
    or None if the token is unknown / invalid.
    """
    with _store_lock:
        return _token_store.get(token)

def validate_direct_key(key_str: str) -> dict | None:
    """
    Validate a direct API key (BTC-XXXX) bypassing token logic.
    Returns a mock session dict if valid, else None.
    """
    key_data = find_key(key_str)
    if not key_data:
        return None
    if not key_data.get("active", True):
        return None
    if _is_expired(key_data):
        return None
        
    return {
        "key": key_str,
        "device_id": key_data.get("device_id", "direct-api"),
        "issued_at": _now_iso()
    }


def revoke_token(token: str) -> bool:
    """Remove a token from the store (logout). Returns True if it existed."""
    with _store_lock:
        return _token_store.pop(token, None) is not None


def active_token_count() -> int:
    """Return number of live tokens (useful for health/debug endpoints)."""
    with _store_lock:
        return len(_token_store)
