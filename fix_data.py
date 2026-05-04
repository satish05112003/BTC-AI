"""
BTC Data Gap Fixer
==================
Loads FULL parquet files, detects timestamp gaps,
fills missing candles from Binance API, saves back.

Usage:
    python fix_data.py
"""
import os
import sys
import time
import logging
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timezone

# ── Bootstrap ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.environ["PYTHONIOENCODING"] = "utf-8"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/fix_data.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

Path("logs").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
BINANCE_BASE = "https://api.binance.com/api/v3/klines"
SYMBOL = "BTCUSDT"
BINANCE_MAX_LIMIT = 1000

TIMEFRAME_CONFIG = {
    "1m":  {"interval": "1m",  "gap_threshold_minutes": 1,  "interval_ms": 60_000},
    "5m":  {"interval": "5m",  "gap_threshold_minutes": 5,  "interval_ms": 300_000},
    "15m": {"interval": "15m", "gap_threshold_minutes": 15, "interval_ms": 900_000},
}

# Binance BTCUSDT listing: 2017-08-17
BINANCE_START_MS = int(datetime(2017, 8, 17, tzinfo=timezone.utc).timestamp() * 1000)


# ── Binance API ───────────────────────────────────────────────────────────────

def _rows_to_dataframe(all_rows: list) -> pd.DataFrame:
    """Convert raw Binance kline rows to a clean DataFrame."""
    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows, columns=[
        "timestamp", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_base",
        "taker_buy_quote", "ignore"
    ])

    df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp")
    df.index.name = "timestamp"
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def fetch_binance_klines(interval: str, start_ms: int, end_ms: int,
                         show_progress: bool = False,
                         label: str = "") -> pd.DataFrame:
    """Fetch klines from Binance with pagination and optional progress display."""
    all_rows = []
    current_start = start_ms
    interval_ms = TIMEFRAME_CONFIG[interval]["interval_ms"]

    # Estimate total candles for progress tracking
    total_estimated = max((end_ms - start_ms) // interval_ms, 1)
    fetched = 0
    fetch_start_time = time.time()

    if show_progress and total_estimated > BINANCE_MAX_LIMIT:
        start_dt = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        end_dt = datetime.fromtimestamp(end_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        print(f"\n{'─'*60}")
        print(f"  FILLING {label}:")
        print(f"  START: {start_dt}")
        print(f"  END:   {end_dt}")
        print(f"  TOTAL: ~{total_estimated:,} candles (estimated)")
        if total_estimated > 100_000:
            print(f"  ⚠️  LARGE GAP DETECTED — THIS MAY TAKE TIME")
        print(f"{'─'*60}")

    while current_start < end_ms:
        params = {
            "symbol": SYMBOL,
            "interval": interval,
            "startTime": current_start,
            "endTime": end_ms,
            "limit": BINANCE_MAX_LIMIT,
        }

        data = _retry_request(BINANCE_BASE, params)
        if not data or len(data) == 0:
            break

        chunk_size = len(data)
        all_rows.extend(data)
        fetched += chunk_size

        # Move start to after last candle
        last_open_time = data[-1][0]
        current_start = last_open_time + interval_ms

        # Progress display
        if show_progress:
            elapsed = time.time() - fetch_start_time
            speed = fetched / elapsed if elapsed > 0 else 0
            pct = min(fetched / total_estimated * 100, 100)
            current_ts = datetime.fromtimestamp(last_open_time / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            print(f"  Fetched: +{chunk_size} candles | Progress: {fetched:,}/{total_estimated:,} ({pct:.1f}%) | Current: {current_ts} | Speed: {speed:.0f}/s")

        # Rate limit protection
        if chunk_size == BINANCE_MAX_LIMIT:
            time.sleep(0.2)
        else:
            break  # Got fewer than limit = no more data

        # Safety: prevent infinite loop if timestamps don't advance
        if current_start <= start_ms:
            logger.warning("Timestamp not advancing — breaking to prevent infinite loop")
            break

    # Completion summary
    if show_progress and fetched > 0:
        elapsed = time.time() - fetch_start_time
        speed = fetched / elapsed if elapsed > 0 else 0
        print(f"  ✅ FETCH COMPLETE | Total: {fetched:,} candles | Time: {elapsed:.1f}s | Speed: {speed:.0f}/s")

    return _rows_to_dataframe(all_rows)


def _retry_request(url: str, params: dict, max_retries: int = 5,
                   backoff_base: float = 2.0):
    """HTTP GET with exponential backoff."""
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=30)
            if resp.status_code == 429:
                wait = backoff_base ** attempt
                logger.warning(f"Rate limited (429). Waiting {wait:.0f}s...")
                time.sleep(wait)
                continue
            if resp.status_code == 418:
                # IP ban — wait longer
                logger.warning("IP banned (418). Waiting 60s...")
                time.sleep(60)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as e:
            wait = backoff_base ** attempt
            logger.warning(f"Request failed (attempt {attempt}/{max_retries}): {e}. "
                           f"Retrying in {wait:.0f}s...")
            time.sleep(wait)
    logger.error(f"All {max_retries} attempts failed")
    return None


# ── Gap Detection ─────────────────────────────────────────────────────────────

def detect_gaps(df: pd.DataFrame, tf: str) -> list:
    """Detect gaps larger than expected interval."""
    config = TIMEFRAME_CONFIG[tf]
    threshold = pd.Timedelta(minutes=config["gap_threshold_minutes"] * 2)

    diffs = df.index.to_series().diff()
    gap_mask = diffs > threshold

    gaps = []
    for idx in df.index[gap_mask]:
        pos = df.index.get_loc(idx)
        gap_start = df.index[pos - 1]
        gap_end = idx
        gap_duration = gap_end - gap_start
        gaps.append({
            "start": gap_start,
            "end": gap_end,
            "duration": gap_duration,
        })

    return gaps


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def fix_timeframe(tf: str):
    """Load, detect gaps, fill from Binance, save."""
    config = TIMEFRAME_CONFIG[tf]
    path = Path("data") / f"btc_{tf}.parquet"

    logger.info(f"\n{'='*60}")
    logger.info(f"PROCESSING: {tf}")
    logger.info(f"{'='*60}")

    # ── Load ──────────────────────────────────────────────────────────────────
    if not path.exists():
        logger.warning(f"File not found: {path}. Will fetch from scratch.")
        df = pd.DataFrame()
    else:
        df = pd.read_parquet(path)

        # Normalize index
        if not isinstance(df.index, pd.DatetimeIndex):
            ts_col = None
            for c in ["timestamp", "datetime", "date", "open_time"]:
                if c in df.columns:
                    ts_col = c
                    break
            if ts_col:
                df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
                df = df.dropna(subset=[ts_col])
                df = df.set_index(ts_col)
            else:
                df.index = pd.to_datetime(df.index, errors="coerce", utc=True)

        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")

        df.index.name = "timestamp"
        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]

        # Remove NaT and pre-2010 rows
        df = df[~df.index.isna()]
        cutoff = pd.Timestamp("2010-01-01", tz="UTC")
        df = df[df.index > cutoff]

        # Ensure numeric OHLCV
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["open", "high", "low", "close", "volume"])
        df = df[(df["open"] > 0) & (df["close"] > 0) & (df["volume"] >= 0)]

        logger.info(f"Loaded {len(df):,} rows | {df.index[0]} → {df.index[-1]}")

    # ── Extend to earliest available ──────────────────────────────────────────
    if not df.empty:
        earliest = int(df.index[0].timestamp() * 1000)
        if earliest > BINANCE_START_MS + config["interval_ms"] * 1000:
            logger.info(f"Fetching pre-data from {datetime.fromtimestamp(BINANCE_START_MS/1000, tz=timezone.utc)} → {df.index[0]}")
            pre_df = fetch_binance_klines(
                tf, BINANCE_START_MS, earliest,
                show_progress=True, label=f"{tf} pre-data"
            )
            if not pre_df.empty:
                logger.info(f"  Fetched {len(pre_df):,} pre-existing candles")
                df = pd.concat([pre_df, df])
                df = df.sort_index()
                df = df[~df.index.duplicated(keep="last")]
    else:
        # Fetch everything from scratch
        logger.info(f"Fetching FULL history from Binance...")
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        df = fetch_binance_klines(
            tf, BINANCE_START_MS, now_ms,
            show_progress=True, label=f"{tf} full history"
        )
        if df.empty:
            logger.error(f"Failed to fetch any data for {tf}")
            return
        logger.info(f"Fetched {len(df):,} candles from scratch")

    # ── Extend to present ─────────────────────────────────────────────────────
    latest = int(df.index[-1].timestamp() * 1000) + config["interval_ms"]
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    if now_ms - latest > config["interval_ms"] * 2:
        logger.info(f"Fetching latest data from {df.index[-1]} → now")
        tail_df = fetch_binance_klines(
            tf, latest, now_ms,
            show_progress=True, label=f"{tf} latest"
        )
        if not tail_df.empty:
            logger.info(f"  Fetched {len(tail_df):,} recent candles")
            df = pd.concat([df, tail_df])
            df = df.sort_index()
            df = df[~df.index.duplicated(keep="last")]

    # ── Detect & fill gaps ────────────────────────────────────────────────────
    gaps = detect_gaps(df, tf)

    if not gaps:
        logger.info(f"✅ No gaps detected in {tf} data")
    else:
        # Calculate total estimated missing candles across all gaps
        total_missing = 0
        for gap in gaps:
            gap_ms = int((gap["end"] - gap["start"]).total_seconds() * 1000)
            total_missing += gap_ms // config["interval_ms"]

        print(f"\n{'='*60}")
        print(f"  ⚠️  GAPS DETECTED IN {tf} DATA")
        print(f"  Total gaps:   {len(gaps)}")
        print(f"  Total missing: ~{total_missing:,} candles")
        print(f"{'='*60}")

        for i, gap in enumerate(gaps):
            logger.info(f"  GAP {i+1}/{len(gaps)}: {gap['start']} → {gap['end']} ({gap['duration']})")

        # Fill each gap with progress tracking
        filled_total = 0
        gaps_filled = 0
        all_gaps_start = time.time()

        for i, gap in enumerate(gaps):
            gap_start_ms = int(gap["start"].timestamp() * 1000) + config["interval_ms"]
            gap_end_ms = int(gap["end"].timestamp() * 1000)

            if gap_end_ms <= gap_start_ms:
                continue

            gap_estimated = (gap_end_ms - gap_start_ms) // config["interval_ms"]

            print(f"\n  ── Gap {i+1}/{len(gaps)} ──")
            print(f"  START: {gap['start']}")
            print(f"  END:   {gap['end']}")
            print(f"  EST:   ~{gap_estimated:,} candles")

            if gap_estimated > 100_000:
                print(f"  ⚠️  LARGE GAP DETECTED — THIS MAY TAKE TIME")

            gap_start_time = time.time()
            gap_df = fetch_binance_klines(
                tf, gap_start_ms, gap_end_ms,
                show_progress=True,
                label=f"Gap {i+1}/{len(gaps)}"
            )

            if not gap_df.empty:
                gap_count = len(gap_df)
                filled_total += gap_count
                gaps_filled += 1
                df = pd.concat([df, gap_df])

                gap_elapsed = time.time() - gap_start_time
                print(f"  ✅ GAP {i+1} FILLED | {gap_count:,} candles | {gap_elapsed:.1f}s")
            else:
                print(f"  ⚠️  Gap {i+1}: No data returned from Binance")

        df = df.sort_index()
        df = df[~df.index.duplicated(keep="last")]

        all_gaps_elapsed = time.time() - all_gaps_start
        print(f"\n{'─'*60}")
        print(f"  ✅ ALL GAPS PROCESSED")
        print(f"  Gaps filled: {gaps_filled}/{len(gaps)}")
        print(f"  Total fetched: {filled_total:,} candles")
        print(f"  Time taken: {all_gaps_elapsed:.1f}s")
        print(f"{'─'*60}")

    # ── Verify remaining gaps ─────────────────────────────────────────────────
    remaining_gaps = detect_gaps(df, tf)
    if remaining_gaps:
        # Some gaps may be legitimate (exchange downtime, maintenance)
        logger.warning(f"  {len(remaining_gaps)} gaps remain (likely exchange downtime)")
        for gap in remaining_gaps[:5]:  # Show first 5
            logger.warning(f"    {gap['start']} → {gap['end']} ({gap['duration']})")
    else:
        logger.info(f"  ✅ All gaps filled for {tf}")

    # ── Final cleanup ─────────────────────────────────────────────────────────
    df = df[~df.index.isna()]
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # Ensure valid OHLCV
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df[(df["open"] > 0) & (df["close"] > 0) & (df["volume"] >= 0)]

    # Fix high/low
    mask = df["high"] < df["low"]
    df.loc[mask, ["high", "low"]] = df.loc[mask, ["low", "high"]].values
    df["high"] = df[["high", "open", "close"]].max(axis=1)
    df["low"] = df[["low", "open", "close"]].min(axis=1)

    # ── Save ──────────────────────────────────────────────────────────────────
    df.to_parquet(path)
    logger.info(f"💾 Saved {len(df):,} rows to {path}")
    logger.info(f"   Range: {df.index[0]} → {df.index[-1]}")

    return df


def main():
    logger.info("=" * 60)
    logger.info("BTC DATA GAP FIXER")
    logger.info("=" * 60)

    start_time = time.time()
    results = {}

    for tf in ["1m", "5m", "15m"]:
        try:
            df = fix_timeframe(tf)
            if df is not None and not df.empty:
                results[tf] = df
        except Exception as e:
            logger.error(f"Failed to process {tf}: {e}", exc_info=True)

    # ── Final Summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - start_time

    print(f"\n{'='*60}")
    print(f"  FINAL DATA SUMMARY")
    print(f"{'='*60}")
    for tf, df in results.items():
        print(f"  {tf:>4s}: {len(df):>12,} rows | {df.index[0]} → {df.index[-1]}")
    print(f"{'─'*60}")
    print(f"  Time: {elapsed/60:.1f} minutes")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
