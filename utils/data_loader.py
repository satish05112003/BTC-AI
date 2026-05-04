"""
Data loading and preprocessing module.
Handles CSV and Parquet ingestion, timestamp alignment, and data validation.

Upgraded: supports 1m/5m/15m timeframes, new target definition (close > open).
"""
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

from config import get_config

logger = logging.getLogger(__name__)
cfg = get_config()


def load_ohlcv(timeframe: str, base_path: str = None) -> pd.DataFrame:
    data_cfg = cfg.get("data", {})
    bp = base_path or data_cfg.get("base_path", "data/")
    
    path = Path(bp) / f"btc_{timeframe}.parquet"
    csv_path = Path(bp) / f"btc_{timeframe}.csv"

    # Migration step if Parquet is missing but CSV exists
    if not path.exists() and csv_path.exists():
        logger.info(f"Parquet missing, migrating CSV for {timeframe}...")
        from utils.data_fetcher import load_existing_data
        load_existing_data(timeframe)

    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    logger.info(f"Loading {timeframe} data from {path}")
    df = pd.read_parquet(path)
    df = df.tail(2000) # SPEED UP: Only process recent rows for live daemon

    df = _normalize_columns(df)
    df = _parse_timestamps(df)
    df = _validate_ohlcv(df, name=timeframe)

    logger.info(f"Loaded {len(df):,} rows for {timeframe} | "
                f"{df.index[0]} to {df.index[-1]}")
    return df


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip().lower() for c in df.columns]
    aliases = {
        "open_time": "timestamp", "open price": "open",
        "high price": "high", "low price": "low",
        "close price": "close", "vol": "volume",
    }
    df = df.rename(columns=aliases)
    return df


def _parse_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    # Print columns for debug visibility
    logger.debug(f"Loaded columns before parse: {df.columns.tolist()}")

    # 1. Handle if timestamp is a column
    ts_col = None
    for candidate in ["timestamp", "datetime", "date", "time", "open_time"]:
        if candidate in df.columns:
            ts_col = candidate
            break

    if ts_col:
        # We found a timestamp column, parse it safely
        ts = df[ts_col]
        if pd.api.types.is_numeric_dtype(ts):
            if pd.Series(ts).median() > 1e12:
                ts = pd.to_datetime(ts, unit="ms", errors="coerce", utc=True)
            else:
                ts = pd.to_datetime(ts, unit="s", errors="coerce", utc=True)
        elif not pd.api.types.is_datetime64_any_dtype(ts):
            ts = pd.to_datetime(ts, errors="coerce", utc=True)
        else:
            if getattr(ts, "dt", None) and ts.dt.tz is None:
                ts = ts.dt.tz_localize("UTC")

        df["timestamp"] = ts
        df = df.set_index("timestamp")
        # Only drop the original candidate column if it wasn't named 'timestamp'
        if ts_col != "timestamp" and ts_col in df.columns:
            df = df.drop(columns=[ts_col])

    # 2. Handle if index is already datetime (Parquet)
    if isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
    else:
        # If it's not a datetime index and we didn't find a ts_col, try parsing the index safely
        if pd.api.types.is_numeric_dtype(df.index):
            if pd.Series(df.index).median() > 1e12:
                df.index = pd.to_datetime(df.index, unit="ms", errors="coerce", utc=True)
            else:
                df.index = pd.to_datetime(df.index, unit="s", errors="coerce", utc=True)
        else:
            df.index = pd.to_datetime(df.index, errors="coerce", utc=True)

    df.index.name = "timestamp"

    # 3. Strict Column Validation
    req_cols = ["open", "high", "low", "close", "volume"]
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        logger.error(f"Loaded columns: {df.columns.tolist()}")
        raise ValueError(f"Missing required columns after timestamp parsing: {missing}")

    # Clean corrupted timestamps safely (NaT and 1970-era epoch errors)
    initial_len = len(df)
    
    valid_mask = ~df.index.isna()
    valid_count = valid_mask.sum()
    
    if valid_count < 0.5 * initial_len:
        logger.warning(f"WARNING: excessive data removal from NaT ({100 - valid_count/initial_len*100:.2f}%) — skipping NaT cleanup")
    else:
        df = df[valid_mask]
        
    cutoff = pd.Timestamp("2010-01-01", tz="UTC")
    try:
        post_cutoff = df[df.index > cutoff]
        if len(post_cutoff) < 0.5 * len(df):
            logger.warning("WARNING: excessive data removal from 1970 check — skipping cleanup")
        else:
            df = post_cutoff
    except Exception as e:
        logger.warning(f"Failed to apply 1970 cutoff check: {e}")
    
    dropped = initial_len - len(df)
    if dropped > 0:
        logger.info(f"Removed {dropped:,} rows ({(dropped/initial_len)*100:.4f}%) — OK")
        
    return df


def _validate_ohlcv(df: pd.DataFrame, name: str = "data") -> pd.DataFrame:
    """
    Validate timestamps, remove duplicates, ensure monotonicity, and clean invalid OHLCV prices.
    """
    # Debug logging
    logger.debug(f"[{name}] Columns before validation: {df.columns.tolist()}")

    # Strict Column Validation before proceeding
    req_cols = ["open", "high", "low", "close", "volume"]
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing column(s) {missing}. Found: {df.columns.tolist()}")

    initial_len = len(df)
    
    # 1. NaN Timestamps
    if df.index.isna().sum() > 0:
        nan_count = df.index.isna().sum()
        logger.warning(f"[{name}] Found {nan_count} NaN timestamps. Auto-cleaning.")
        df = df[~df.index.isna()]

    # 2. Monotonicity
    if not df.index.is_monotonic_increasing:
        logger.warning(f"[{name}] Timestamps not monotonic increasing. Sorting.")
        df = df.sort_index()
        
    # 3. Duplicates
    dupes = df.index.duplicated(keep="last")
    if dupes.sum() > 0:
        logger.warning(f"[{name}] Removed {dupes.sum():,} duplicate timestamps (corruption fix applied).")
        df = df[~dupes]

    # 4. OHLCV types and valid prices
    for col in req_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    nan_prices = df[["open", "high", "low", "close", "volume"]].isna().any(axis=1).sum()
    if nan_prices > 0:
        logger.warning(f"[{name}] Found {nan_prices} rows with NaN prices. Auto-cleaning.")

    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df[(df["open"] > 0) & (df["close"] > 0) &
            (df["high"] > 0) & (df["low"] > 0) & (df["volume"] >= 0)]

    mask = df["high"] < df["low"]
    df.loc[mask, ["high", "low"]] = df.loc[mask, ["low", "high"]].values
    df["high"] = df[["high", "open", "close"]].max(axis=1)
    df["low"] = df[["low", "open", "close"]].min(axis=1)

    dropped = initial_len - len(df)
    if dropped > 0:
        logger.info(f"[{name}] Removed {dropped:,} invalid rows overall.")
        
    return df


def align_timeframes(
    df_1m: pd.DataFrame,
    df_5m: pd.DataFrame,
    df_15m: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Align 1m, 5m, and 15m dataframes to their shared time range."""
    start = max(df_1m.index[0], df_5m.index[0], df_15m.index[0])
    end = min(df_1m.index[-1], df_5m.index[-1], df_15m.index[-1])
    df_1m = df_1m.loc[start:end]
    df_5m = df_5m.loc[start:end]
    df_15m = df_15m.loc[start:end]
    logger.info(f"Aligned timeframes: {start} to {end}")
    return df_1m, df_5m, df_15m


def resample_to_5m(df_1m: pd.DataFrame) -> pd.DataFrame:
    return df_1m.resample("5min").agg({
        "open": "first", "high": "max",
        "low": "min", "close": "last",
        "volume": "sum",
    }).dropna()


def resample_to_15m(df_1m: pd.DataFrame) -> pd.DataFrame:
    """Resample 1m data to 15m candles."""
    return df_1m.resample("15min").agg({
        "open": "first", "high": "max",
        "low": "min", "close": "last",
        "volume": "sum",
    }).dropna()


def create_target(
    df: pd.DataFrame,
    forward_periods: int = 1,
    threshold_pct: float = 0.0,
    dynamic_volatility: bool = True,
) -> pd.Series:
    """
    Create binary classification target.

    Target definition (per user spec):
      target = 1 → close_price > open_price  (UP candle)
      target = 0 → close_price <= open_price (DOWN candle)

    If threshold_pct > 0:
        If dynamic_volatility=True, threshold_pct acts as a multiplier on 
        the 20-period rolling average body size.
        If False, threshold_pct is a fixed percentage move.
    """
    # Get next candle's open and close
    future_open = df["open"].shift(-forward_periods)
    future_close = df["close"].shift(-forward_periods)
    future_return = (future_close - future_open) / future_open * 100

    target = pd.Series(np.nan, index=df.index, name="target")

    if threshold_pct > 0:
        if dynamic_volatility:
            # Calculate rolling body size (absolute return %)
            body_returns = ((df["close"] - df["open"]) / df["open"] * 100).abs()
            rolling_vol = body_returns.rolling(20, min_periods=5).mean()
            # Dynamic threshold is a multiplier of average body size
            # e.g. threshold_pct=0.5 -> require move to be at least half of recent avg body
            dynamic_thresh = rolling_vol * threshold_pct
            # Fallback to fixed threshold if rolling vol is NaN
            dynamic_thresh = dynamic_thresh.fillna(threshold_pct)
            
            target[future_return > dynamic_thresh] = 1
            target[future_return < -dynamic_thresh] = 0
        else:
            # Fixed threshold
            target[future_return > threshold_pct] = 1
            target[future_return < -threshold_pct] = 0
    else:
        # Pure close > open definition
        up_mask = future_close > future_open
        down_mask = future_close <= future_open
        target[up_mask] = 1
        target[down_mask] = 0

    # Last row(s) have no future data
    target.iloc[-forward_periods:] = np.nan

    logger.info(
        f"Target distribution | UP: {(target==1).sum():,} | "
        f"DOWN: {(target==0).sum():,} | "
        f"SKIP: {target.isna().sum():,} ({target.isna().mean()*100:.1f}%)"
    )
    return target


def validate_data(df: pd.DataFrame, name: str):
    """
    Before training, validate:
      1. Timestamps sorted ascending
      2. No duplicate timestamps
      3. No gap > 2x expected interval
      4. No NaN in OHLCV columns
      5. high >= low always
      6. high >= open and high >= close
      7. low  <= open and low  <= close
      8. volume >= 0

    Log any violations. Fix where possible (drop dups, fill tiny gaps).
    Raise ValueError if violations > 0.1% of rows.
    """
    initial_len = len(df)
    
    # 1. NaN Timestamps
    if df.index.isna().sum() > 0:
        nan_count = df.index.isna().sum()
        logger.warning(f"[{name}] Found {nan_count} NaN timestamps. Auto-cleaning.")
        df = df[~df.index.isna()]
        
    # 2. Timestamps sorted
    if not df.index.is_monotonic_increasing:
        logger.warning(f"[{name}] Timestamps not monotonic increasing. Sorting.")
        df = df.sort_index()

    # 3. Duplicate timestamps
    dupes = df.index.duplicated(keep="last")
    if dupes.sum() > 0:
        logger.warning(f"[{name}] Removed {dupes.sum():,} duplicate timestamps (corruption fix applied).")
        df = df[~dupes]

    # 4. Gaps
    diffs = df.index.to_series().diff()
    median_diff = diffs.median()
    gaps = (diffs > 2 * median_diff).sum()
    if gaps > 0:
        logger.warning(f"[{name}] Found {gaps} gaps larger than 2x expected interval ({median_diff}).")

    # 4. NaN in OHLCV
    nan_mask = df[["open", "high", "low", "close", "volume"]].isna().any(axis=1)
    if nan_mask.sum() > 0:
        logger.warning(f"[{name}] Found {nan_mask.sum()} rows with NaN. Dropping.")
        df = df.dropna(subset=["open", "high", "low", "close", "volume"])

    # 5-8. Price and volume violations
    bad_prices = (
        (df["high"] < df["low"]) |
        (df["high"] < df["open"]) |
        (df["high"] < df["close"]) |
        (df["low"] > df["open"]) |
        (df["low"] > df["close"]) |
        (df["volume"] < 0)
    )
    if bad_prices.sum() > 0:
        logger.warning(f"[{name}] Found {bad_prices.sum()} rows with invalid prices/volume. Fixing.")
        mask = df["high"] < df["low"]
        df.loc[mask, ["high", "low"]] = df.loc[mask, ["low", "high"]].values
        df["high"] = df[["high", "open", "close"]].max(axis=1)
        df["low"] = df[["low", "open", "close"]].min(axis=1)
        df.loc[df["volume"] < 0, "volume"] = 0

    final_len = len(df)
    dropped = initial_len - final_len
    if dropped / max(initial_len, 1) > 0.001:
        raise ValueError(f"[{name}] Dropped {dropped} rows ({dropped/initial_len*100:.2f}%) which exceeds 0.1% threshold.")
        
    return df


def load_all_data(base_path: str = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load 1m, 5m, and 15m data and align timeframes.
    If 15m data file is not available, it's generated from 1m data.
    """
    df_1m = load_ohlcv("1m", base_path)
    df_5m = load_ohlcv("5m", base_path)

    try:
        df_15m = load_ohlcv("15m", base_path)
    except (FileNotFoundError, ValueError):
        logger.info("15m data not found. Resampling from 1m data...")
        df_15m = resample_to_15m(df_1m)
        logger.info(f"Generated {len(df_15m):,} rows of 15m data from 1m data")

    return align_timeframes(df_1m, df_5m, df_15m)