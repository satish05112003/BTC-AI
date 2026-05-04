"""
generate_keys.py
────────────────
CLI tool to generate and store BTC access keys.

Usage:
  python generate_keys.py              # generates 1 key (interactive prompt)
  python generate_keys.py 10           # generates 10 keys
  python generate_keys.py --count 10  # same, explicit flag

Key format:  BTC-XXXXXXXXXX
  • 10 characters: uppercase A-Z + digits 0-9
  • Guaranteed unique within the current keys.json
"""

import sys
import random
import string
import argparse
from pathlib import Path

# ── Bootstrap: ensure script works from any working directory ─────────────────
ROOT = Path(__file__).resolve().parent
import os
os.chdir(ROOT)

# ── Import key utilities ───────────────────────────────────────────────────────
from keys import load_keys, save_keys, make_key_object

# ── Key generation ─────────────────────────────────────────────────────────────

_ALPHABET = string.ascii_uppercase + string.digits   # A-Z0-9
_KEY_BODY_LEN = 10                                   # characters after "BTC-"


def _generate_raw() -> str:
    """Return a single random key string in BTC-XXXXXXXXXX format."""
    body = "".join(random.choices(_ALPHABET, k=_KEY_BODY_LEN))
    return f"BTC-{body}"


def generate_unique_keys(count: int) -> list[str]:
    """
    Generate `count` unique keys that don't already exist in keys.json.
    Returns list of new key strings.
    """
    existing = {kd["key"] for kd in load_keys()}
    new_keys: list[str] = []
    max_attempts = count * 100   # safety ceiling — virtually impossible to exhaust

    attempts = 0
    while len(new_keys) < count and attempts < max_attempts:
        candidate = _generate_raw()
        if candidate not in existing and candidate not in new_keys:
            new_keys.append(candidate)
        attempts += 1

    if len(new_keys) < count:
        # Extremely unlikely with a 36^10 ≈ 3.6 trillion key space
        print(f"[WARN] Could only generate {len(new_keys)} unique keys (requested {count}).")

    return new_keys


# ── Storage ────────────────────────────────────────────────────────────────────

def append_keys(key_strings: list[str]) -> list[dict]:
    """
    Build key objects and append them to keys.json.
    Returns the list of newly added key objects.
    """
    keys = load_keys()
    new_objects = [make_key_object(k) for k in key_strings]
    keys.extend(new_objects)
    ok = save_keys(keys)
    if not ok:
        print("[ERROR] Failed to save keys.json — check file permissions.")
    return new_objects


# ── CLI entry point ────────────────────────────────────────────────────────────

def _parse_args() -> int:
    """Parse CLI arguments; return the requested count."""
    parser = argparse.ArgumentParser(
        description="Generate BTC access keys and store them in keys.json"
    )
    parser.add_argument(
        "count",
        nargs="?",
        type=int,
        default=None,
        help="Number of keys to generate (default: prompted interactively)",
    )
    parser.add_argument(
        "--count", "-n",
        dest="count_flag",
        type=int,
        default=None,
        metavar="N",
        help="Number of keys to generate",
    )
    args = parser.parse_args()

    count = args.count_flag or args.count
    if count is None:
        try:
            count = int(input("How many keys to generate? ").strip())
        except (ValueError, EOFError):
            print("[ERROR] Invalid input. Please enter a whole number.")
            sys.exit(1)

    if count <= 0:
        print("[ERROR] Count must be a positive integer.")
        sys.exit(1)

    return count


def main() -> None:
    count = _parse_args()

    print(f"\n[*] Generating {count} key(s)...\n")

    # Generate unique keys
    new_key_strings = generate_unique_keys(count)

    # Append to store
    new_objects = append_keys(new_key_strings)

    # Pretty-print results
    print("-" * 48)
    print(f"{'KEY':<30}  {'CREATED AT'}")
    print("-" * 48)
    for obj in new_objects:
        print(f"  {obj['key']:<28}  {obj['created_at'][:19].replace('T', ' ')} UTC")
    print("-" * 48)
    print(f"\n[OK] {len(new_objects)} key(s) appended to keys.json\n")

    # Quick summary of total store
    total = len(load_keys())
    print(f"[DB] Total keys in store: {total}")


if __name__ == "__main__":
    main()
