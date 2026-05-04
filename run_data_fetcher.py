"""
Standalone Runner for Data Fetching
Only updates parquet files so multiple models don't step on each other.
"""
import os
import sys
import time
import pytz
from datetime import datetime, timedelta
from pathlib import Path

# ── Bootstrap ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.environ["PYTHONIOENCODING"] = "utf-8"

from utils.data_fetcher import fetch_all_timeframes

IST = pytz.timezone("Asia/Kolkata")

def sleep_until_next_candle():
    now = datetime.now(IST)
    # next 5-min mark
    next_minute = (now.minute // 5 + 1) * 5
    if next_minute == 60:
        next_run = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    else:
        next_run = now.replace(minute=next_minute, second=0, microsecond=0)
    
    sleep_sec = (next_run - now).total_seconds()
    print(f"Sleeping {sleep_sec:.2f}s until {next_run}")
    time.sleep(sleep_sec)

if __name__ == "__main__":
    print("Initial sync of all data...")
    try:
        fetch_all_timeframes(full_history=False)
    except Exception as e:
        print("Error syncing initial data:", e)

    while True:
        sleep_until_next_candle()
        print("Fetching latest data...")
        try:
            fetch_all_timeframes(full_history=False)
        except Exception as e:
            print("Error fetching data:", e)
