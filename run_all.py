"""
Controller script to run data fetcher and both models simultaneously.
Cloud-ready: uses relative paths anchored to the script's own directory.
"""
import subprocess
import sys
import os
from pathlib import Path

# Anchor to the directory this file lives in so relative imports always work
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # ensure CWD == project root regardless of how this is launched

def main():
    print("Starting BTC system...")
    print("Fetcher + OLD + NEW models running in parallel...")
    print("Press Ctrl+C to stop all processes.")

    procs = {}
    try:
        procs["fetcher"]    = subprocess.Popen([sys.executable, str(ROOT / "run_data_fetcher.py")], cwd=ROOT)
        procs["old_model"]  = subprocess.Popen([sys.executable, str(ROOT / "run_old_model.py")],   cwd=ROOT)
        procs["new_model"]  = subprocess.Popen([sys.executable, str(ROOT / "run_new_model.py")],   cwd=ROOT)
        procs["api_server"] = subprocess.Popen([sys.executable, str(ROOT / "api_server.py")],      cwd=ROOT)
        procs["ws_price"]   = subprocess.Popen([sys.executable, str(ROOT / "ws_price_server.py")], cwd=ROOT)

        for p in procs.values():
            p.wait()

    except KeyboardInterrupt:
        print("\nStopping all processes...")
        for p in procs.values():
            p.terminate()
        for p in procs.values():
            p.wait()
        print("All processes stopped cleanly.")

if __name__ == "__main__":
    main()
