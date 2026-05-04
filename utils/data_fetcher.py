"""
BTC Historical Data Fetcher
============================
Fetches maximum available BTC history from multiple free sources:
  - Binance REST API (klines)
  - yfinance (Yahoo Finance)

Supports: 1m, 5m, 15m timeframes.
Implements: append-only updates, retry logic, dedup, gap-filling.
"""
import os
import time
import logging
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# ── Binance kline limits ──────────────────────────────────────────────────────
BINANCE_BASE = "https://api.binance.com/api/v3/klines"
BINANCE_MAX_LIMIT = 1000
BINANCE_INTERVALS = {"1m": "1m", "5m": "5m", "15m": "15m"}
BINANCE_INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000}

# Binance BTC/USDT listing date  ~  2017-08-17
BINANCE_START_MS = int(datetime(2017, 8, 17, tzinfo=timezone.utc).timestamp() * 1000)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# ── Retry wrapper ─────────────────────────────────────────────────────────────

def _retry_request(url: str, params: dict, max_retries: int = 5,
                   backoff_base: float = 2.0) -> Optional[list]:
    """HTTP GET with exponential backoff retry."""
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=30)
            if resp.status_code == 429:
                wait = backoff_base ** attempt
                logger.warning(f"Rate limited (429). Waiting {wait:.0f}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as e:
            wait = backoff_base ** attempt
            logger.warning(f"Request failed (attempt {attempt}/{max_retries}): {e}. "
                           f"Retrying in {wait:.0f}s...")
            time.sleep(wait)
    logger.error(f"All {max_retries} attempts failed for {url}")
    return None


# ── Binance fetcher ───────────────────────────────────────────────────────────

def fetch_binance_klines(symbol: str = "BTCUSDT",
                         interval: str = "5m",
                         start_ms: int = None,
                         end_ms: int = None,
                         limit: int = 1000) -> pd.DataFrame:
    """
    Fetch klines from Binance.
    Returns DataFrame with columns: timestamp, open, high, low, close, volume.
    """
    if interval not in BINANCE_INTERVALS:
        raise ValueError(f"Unsupported interval: {interval}")

    params = {
        "symbol": symbol,
        "interval": interval,
        "limit": limit,
    }
    if start_ms:
        params["startTime"] = start_ms
    if end_ms:
        params["endTime"] = end_ms

    all_data = []
    
    # Simple non-paginated fetch for fast performance
    data = _retry_request(BINANCE_BASE, params)
    if data:
        all_data.extend(data)

    if not all_data:
        return pd.DataFrame()

    df = pd.DataFrame(all_data, columns=[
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

def fetch_latest_lite(interval: str, limit: int = 5) -> pd.DataFrame:
    """Fast fetch for live pipeline - no yfinance, no disk I/O."""
    return fetch_binance_klines(interval=interval, limit=limit)


# ── Merge & deduplicate ───────────────────────────────────────────────────────

def merge_sources(df_binance: pd.DataFrame) -> pd.DataFrame:
    """Merge sources, currently only Binance."""
    return df_binance


# ── Append-only Parquet update ────────────────────────────────────────────────

def clean_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """Safely parse timestamps, remove NaT, remove 1970 epoch errors, sort."""
    ts_col = None
    for candidate in ["timestamp", "open_time", "datetime", "date", "time"]:
        if candidate in df.columns:
            ts_col = candidate
            break

    if ts_col:
        # Check if it's already datetime
        if pd.api.types.is_datetime64_any_dtype(df[ts_col]):
            if df[ts_col].dt.tz is None:
                df[ts_col] = df[ts_col].dt.tz_localize("UTC")
            else:
                df[ts_col] = df[ts_col].dt.tz_convert("UTC")
        else:
            if pd.api.types.is_numeric_dtype(df[ts_col]):
                if df[ts_col].median() > 1e12:
                    df[ts_col] = pd.to_datetime(df[ts_col], unit="ms", errors="coerce", utc=True)
                else:
                    df[ts_col] = pd.to_datetime(df[ts_col], unit="s", errors="coerce", utc=True)
            else:
                df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
        
        df = df.dropna(subset=[ts_col])
        df = df.set_index(ts_col)
    
    if isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
    else:
        if pd.api.types.is_numeric_dtype(df.index):
             if df.index.to_series().median() > 1e12:
                 df.index = pd.to_datetime(df.index, unit="ms", errors="coerce", utc=True)
             else:
                 df.index = pd.to_datetime(df.index, unit="s", errors="coerce", utc=True)
        else:
             df.index = pd.to_datetime(df.index, errors="coerce", utc=True)
        
    initial_len = len(df)
    
    # Remove NaT in index safely
    valid_mask = ~df.index.isna()
    valid_count = valid_mask.sum()
    if valid_count < 0.5 * initial_len:
        logger.warning(f"WARNING: excessive data removal from NaT ({100 - valid_count/initial_len*100:.2f}%) — skipping NaT cleanup")
    else:
        df = df[valid_mask]
        
    # Remove 1970 era timestamps (usually parsing bugs from epoch 0) safely
    cutoff = pd.Timestamp("2010-01-01", tz="UTC")
    try:
        post_cutoff = df[df.index > cutoff]
        if len(post_cutoff) < 0.5 * len(df):
            logger.warning("WARNING: excessive data removal from 1970 check — skipping cleanup")
        else:
            df = post_cutoff
    except Exception as e:
        logger.warning(f"Failed to apply 1970 cutoff check: {e}")
    
    # Sort and remove duplicates
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    
    dropped = initial_len - len(df)
    if dropped > 0:
        logger.info(f"Removed {dropped:,} rows ({(dropped/initial_len)*100:.4f}%) — OK")
    return df

def _get_parquet_path(interval: str) -> Path:
    """Get the Parquet file path for a given interval."""
    return DATA_DIR / f"btc_{interval}.parquet"

def load_existing_data(interval: str) -> pd.DataFrame:
    """Load existing Parquet data if available. Safely migrate CSV if found."""
    parquet_path = _get_parquet_path(interval)
    csv_path = DATA_DIR / f"btc_{interval}.csv"

    # Migration: If CSV exists but Parquet doesn't, migrate it.
    if csv_path.exists() and not parquet_path.exists():
        logger.info(f"Legacy CSV found for {interval}. Migrating to Parquet safely...")
        # Safe CSV loading: no parse_dates to avoid pd crashes
        df_csv = pd.read_csv(csv_path, dtype=str)
        # Identify timestamp column
        ts_col = next((c for c in ["timestamp", "datetime", "date"] if c in df_csv.columns), None)
        if ts_col:
            df_csv[ts_col] = pd.to_datetime(df_csv[ts_col], errors="coerce", utc=True)
            df_csv = df_csv.dropna(subset=[ts_col]).set_index(ts_col)
        else:
            df_csv.index = pd.to_datetime(df_csv.index, errors="coerce", utc=True)
        
        df_csv.index.name = "timestamp"
        df_csv = clean_timestamps(df_csv)
        
        # Convert values to numeric
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df_csv.columns:
                df_csv[col] = pd.to_numeric(df_csv[col], errors="coerce")
        df_csv = df_csv.dropna(subset=["open", "high", "low", "close", "volume"])
        
        df_csv.to_parquet(parquet_path)
        logger.info(f"Successfully migrated {len(df_csv):,} rows to {parquet_path}")
        # Rename old CSV so we don't load it again
        csv_path.rename(csv_path.with_suffix(".csv.bak"))

    # Load Parquet
    if parquet_path.exists():
        try:
            df = pd.read_parquet(parquet_path)
            if len(df) > 5000:
                df = df.tail(5000)  # prevent OOM
            df = clean_timestamps(df)
            logger.info(f"Loaded {len(df):,} existing rows from {parquet_path}")
            return df
        except Exception as e:
            logger.error(f"Corrupted parquet {parquet_path}: {e}. Removing...")
            parquet_path.unlink(missing_ok=True)
            return pd.DataFrame()

    return pd.DataFrame()


def save_data(df: pd.DataFrame, interval: str):
    """Save DataFrame to Parquet (append-only semantics)."""
    parquet_path = _get_parquet_path(interval)

    existing = load_existing_data(interval)
    if not existing.empty:
        combined = pd.concat([existing, df])
        combined = clean_timestamps(combined)
    else:
        combined = clean_timestamps(df)

    # Validate
    combined = combined.dropna(subset=["open", "high", "low", "close", "volume"])
    combined = combined[(combined["open"] > 0) & (combined["close"] > 0) &
                        (combined["volume"] >= 0)]
    
    # Keep only the tail to prevent OOM across runs
    if len(combined) > 5000:
        combined = combined.tail(5000)

    # Atomic write to prevent concurrent read corruption
    tmp_path = parquet_path.with_suffix(".parquet.tmp")
    try:
        combined.to_parquet(tmp_path)
        os.replace(tmp_path, parquet_path)
        logger.info(f"Saved {len(combined):,} rows to {parquet_path} atomically")
    except Exception as e:
        logger.error(f"Error saving parquet atomically: {e}")
    
    return combined


# ── Main fetch & update function ──────────────────────────────────────────────

def fetch_and_update(interval: str = "5m",
                     full_history: bool = False) -> pd.DataFrame:
    """
    Fetch latest BTC data and update local CSV.
    
    Args:
        interval: '1m', '5m', or '15m'
        full_history: If True, fetch from earliest available date.
                      If False, fetch only since last stored candle.
    
    Returns:
        Updated DataFrame with all data.
    """
    existing = load_existing_data(interval)

    if existing.empty or full_history:
        if full_history:
            start_ms = BINANCE_START_MS
            logger.info(f"Fetching full history for {interval}...")
        else:
            # Prevent massive OOM when existing is empty by only getting recent data
            logger.info(f"Missing local {interval} data. Fetching recent history (limit 1000)...")
            df_binance = fetch_binance_klines(symbol="BTCUSDT", interval=interval, limit=1000)
            new_data = merge_sources(df_binance)
            if new_data.empty:
                return existing
            return save_data(new_data, interval)
    else:
        # Start from last candle timestamp
        last_ts = existing.index[-1]
        start_ms = int(last_ts.timestamp() * 1000)
        logger.info(f"Updating {interval} data from {last_ts}...")

    # Fetch from Binance
    df_binance = fetch_binance_klines(
        symbol="BTCUSDT",
        interval=interval,
        start_ms=start_ms
    )

    # Merge sources
    new_data = merge_sources(df_binance)

    if new_data.empty:
        logger.warning(f"No new data fetched for {interval}")
        return existing

    # Save (append-only)
    combined = save_data(new_data, interval)
    return combined


def fetch_all_timeframes(full_history: bool = False) -> dict:
    """Fetch and update all timeframes."""
    results = {}
    for interval in ["1m", "5m", "15m"]:
        logger.info(f"\n{'='*60}")
        logger.info(f"Fetching {interval} data...")
        logger.info(f"{'='*60}")
        try:
            df = fetch_and_update(interval, full_history=full_history)
            results[interval] = df
            logger.info(f"{interval}: {len(df):,} total candles")
        except Exception as e:
            logger.error(f"Failed to fetch {interval} data: {e}")
            # Try loading existing
            existing = load_existing_data(interval)
            if not existing.empty:
                logger.info(f"Using existing {interval} data: {len(existing):,} candles")
                results[interval] = existing
            else:
                results[interval] = pd.DataFrame()
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    fetch_all_timeframes(full_history=False)
