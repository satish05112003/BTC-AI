"""
keys.py
───────
Key storage utilities for the BTC prediction backend.

Provides:
  load_keys()         → list of all key dicts
  save_keys(keys)     → persist list atomically (no corruption on crash)
  find_key(key_str)   → return matching key dict or None
  update_key(kd)      → upsert a key dict back to the store

Key object schema:
  {
    "key":        str,    # e.g. "BTC-ABCD123456"
    "used":       bool,   # has ever been activated
    "device_id":  str|null,
    "active":     bool,
    "created_at": str,    # ISO-8601 UTC
    "expires_at": str|null,
    "last_used":  str|null
  }
"""

import json
import os
import threading
from pathlib import Path
from datetime import datetime, timezone

# ── Config ────────────────────────────────────────────────────────────────────
KEYS_FILE = Path("keys.json")

# Thread lock so concurrent web requests don't race on the file
_lock = threading.Lock()


# ── Internal helpers ──────────────────────────────────────────────────────────

def _now_iso() -> str:
    """Return current UTC time as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _ensure_file() -> None:
    """Create keys.json with an empty list if it doesn't exist."""
    if not KEYS_FILE.exists():
        KEYS_FILE.write_text("[]", encoding="utf-8")


# ── Public API ────────────────────────────────────────────────────────────────

def load_keys() -> list:
    """
    Load all keys from keys.json.
    Returns [] on any error (missing file, corrupt JSON, wrong type).
    """
    _ensure_file()
    try:
        raw = KEYS_FILE.read_text(encoding="utf-8").strip()
        data = json.loads(raw) if raw else []
        if not isinstance(data, list):
            return []
        return data
    except (json.JSONDecodeError, OSError):
        return []


def save_keys(keys: list) -> bool:
    """
    Persist the full key list atomically.
    Writes to a temp file first, then renames — prevents partial writes.
    Returns True on success, False on error.
    """
    _ensure_file()
    tmp = KEYS_FILE.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(keys, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, KEYS_FILE)
        return True
    except OSError as exc:
        print(f"[keys] ERROR saving keys.json: {exc}")
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def find_key(key_str: str) -> dict | None:
    """
    Look up a key by its string value.
    Returns the key dict, or None if not found.
    """
    for kd in load_keys():
        if kd.get("key") == key_str:
            return kd
    return None


def update_key(key_data: dict) -> bool:
    """
    Update an existing key in the store (matched by 'key' field).
    If the key doesn't exist yet, it is appended (upsert).
    Returns True on success.
    """
    with _lock:
        keys = load_keys()
        target = key_data.get("key")
        for i, kd in enumerate(keys):
            if kd.get("key") == target:
                keys[i] = key_data
                return save_keys(keys)
        # Not found → append
        keys.append(key_data)
        return save_keys(keys)


def make_key_object(key_str: str) -> dict:
    """
    Build a fresh key object with all required fields.
    Useful when generating new keys.
    """
    return {
        "key":        key_str,
        "used":       False,
        "device_id":  None,
        "active":     True,
        "created_at": _now_iso(),
        "expires_at": None,
        "last_used":  None,
    }
