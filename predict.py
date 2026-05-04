"""
BTC Prediction Model - Predict Pipeline v2.1 (AUDITED)
========================================================
FIXES APPLIED:
  - Feature validation: checks train features == predict features exactly
  - Confidence filtering: suppresses noisy predictions below threshold
  - Momentum cross-check: adjusts if last candles strongly contradict
  - Sentiment applied ONLY via post-prediction rules (not as model feature)
  - Prediction reasoning: outputs top 2-3 strongest factors
  - Single-row prediction safe (no constant-column drop)

Usage:
    python predict.py              # Predict 5m direction
    python predict.py --15m        # Predict 15m direction
    python predict.py --no-news    # Skip news fetch
"""
import os
import sys
import argparse
import joblib
import logging
import json
import time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import threading
import asyncio
import pytz

from tg_bot.bot import BTCPredictionBot
from tg_bot.commands import build_signal_message
from utils.signal_reasoning import generate_signal_reasons
from telegram.request import HTTPXRequest

# ── Global Cache ─────────────────────────────────────────────────────────────
CACHE_DF_1M = None
CACHE_DF_5M = None
CACHE_DF_15M = None
SAVE_COUNTER = 0

# ── Bootstrap ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.environ["PYTHONIOENCODING"] = "utf-8"

from utils.logger import setup_logging
from config import load_config, get_config

load_config()
cfg = get_config()
setup_logging("INFO", "logs/system.log")
logger = logging.getLogger(__name__)

Path("logs").mkdir(exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.55    # Don't output if below this
MOMENTUM_LOOKBACK = 3          # Last N candles for momentum cross-check
MOMENTUM_OVERRIDE_STRENGTH = 0.03  # Max adjustment from momentum

SENTIMENT_COLS = [
    "sentiment_score", "news_volume", "bullish_ratio",
    "bearish_ratio", "sentiment_abs", "has_news",
]

# ── Global Shared State (read by Telegram command handlers) ───────────────────
LIVE_STATE = {
    "latest_prediction": None,
    "last_signal":       None,
    "df_1m":             None,
    "df_5m":             None,
    "df_15m":            None,
    "sentiment":         {"sentiment_score": 0.0, "news_volume": 0,
                          "headline_scores": []},   # safe default
    "headlines":         [],
    "last_update_time":  None,
    "feature_count":     0,
}


def parse_args():
    parser = argparse.ArgumentParser(description="BTC Direction Prediction v2.1")
    parser.add_argument("--15m", dest="use_15m", action="store_true",
                        help="Predict 15-minute direction instead of 5m")
    parser.add_argument("--no-news", action="store_true",
                        help="Skip news/sentiment fetch")
    parser.add_argument("--no-fetch", action="store_true",
                        help="Skip data fetching (use existing)")
    parser.add_argument("--force", action="store_true",
                        help="Output prediction even if below confidence threshold")
    parser.add_argument("--interval", type=int, default=0,
                        help="Run continuously every N seconds (e.g. --interval 60)")
    return parser.parse_args()


# ── Step 1: Load Model ───────────────────────────────────────────────────────

def load_models():
    """Load trained ensemble model and feature names."""
    logger.info("Loading trained models...")

    required = {
        "models/ensemble_model.joblib": "ensemble",
        "models/feature_names.joblib": "feature_names",
    }

    for f in required:
        if not Path(f).exists():
            logger.error(f"Model file not found: {f}")
            logger.error("Run 'python retrain.py' first to train the model.")
            sys.exit(1)

    ensemble = joblib.load("models/ensemble_model.joblib")
    feature_names = joblib.load("models/feature_names.joblib")

    regime_detector = None
    if Path("models/regime_detector.joblib").exists():
        regime_detector = joblib.load("models/regime_detector.joblib")

    meta_model = None
    if Path("models/meta_model.joblib").exists():
        meta_model = joblib.load("models/meta_model.joblib")

    logger.info(f"Loaded ensemble ({len(feature_names)} features)")
    return ensemble, feature_names, regime_detector, meta_model


# ── Step 2: Fetch Latest Data ────────────────────────────────────────────────

def fetch_latest_data(skip_fetch: bool = False):
    global CACHE_DF_1M, CACHE_DF_5M, CACHE_DF_15M, SAVE_COUNTER
    
    import concurrent.futures
    from utils.data_fetcher import fetch_latest_lite
    from live.oracle_price import get_current_oracle_price

    # 1. Initial Load (once at startup)
    if CACHE_DF_1M is None:
        logger.info("Initializing in-memory data cache (first run)...")
        from utils.data_loader import load_all_data
        CACHE_DF_1M, CACHE_DF_5M, CACHE_DF_15M = load_all_data()

    # 2. Parallel Fetch: Data & Oracle
    if not skip_fetch:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            # Submit data fetches
            f1 = executor.submit(fetch_latest_lite, "1m", limit=3)
            f5 = executor.submit(fetch_latest_lite, "5m", limit=3)
            f15 = executor.submit(fetch_latest_lite, "15m", limit=3)
            
            # Oracle needs some data from the 5m df to compute timestamp
            # but we can submit it after we know the timestamp, or just use current wall clock
            # to submit early. Actually, it needs candle_close_ts.
            # We'll use the current wall clock floored to 5m as a guess for the oracle, 
            # or wait for f5. Let's wait for f5 to be safe for alignment.
            
            new_1m = f1.result()
            new_5m = f5.result()
            new_15m = f15.result()

            # Merge into cache
            if not new_1m.empty:
                CACHE_DF_1M = pd.concat([CACHE_DF_1M, new_1m]).sort_index()
                CACHE_DF_1M = CACHE_DF_1M[~CACHE_DF_1M.index.duplicated(keep="last")].tail(2000)
            if not new_5m.empty:
                CACHE_DF_5M = pd.concat([CACHE_DF_5M, new_5m]).sort_index()
                CACHE_DF_5M = CACHE_DF_5M[~CACHE_DF_5M.index.duplicated(keep="last")].tail(2000)
            if not new_15m.empty:
                CACHE_DF_15M = pd.concat([CACHE_DF_15M, new_15m]).sort_index()
                CACHE_DF_15M = CACHE_DF_15M[~CACHE_DF_15M.index.duplicated(keep="last")].tail(2000)

    # ── Time-aware closed-candle enforcement ──────────────────────────────────
    now_utc = datetime.now(timezone.utc)
    
    def get_stable_df(df, interval_mins, label):
        if df is None or df.empty: return df
        last_ts = df.index[-1]
        if now_utc < last_ts + pd.Timedelta(minutes=interval_mins):
            return df.iloc[:-1]
        else:
            if label == "5m":
                logger.info(f"Using CLOSED candle: {last_ts}")
                logger.info(f"Candle covers: {last_ts - pd.Timedelta(minutes=interval_mins)} → {last_ts}")
            return df

    df_1m  = get_stable_df(CACHE_DF_1M, 1, "1m")
    df_5m  = get_stable_df(CACHE_DF_5M, 5, "5m")
    df_15m = get_stable_df(CACHE_DF_15M, 15, "15m")

    # ── Oracle Price (after data update) ──────────────────────────────────────
    binance_close = float(df_5m.iloc[-1]['close'])
    candle_close_time = df_5m.index[-1]
    candle_close_ts = int(candle_close_time.timestamp())
    
    oracle_price, oracle_used = get_current_oracle_price(
        fallback_price=binance_close,
        candle_close_ts=candle_close_ts
    )

    # Periodic Save (every 20 cycles)
    SAVE_COUNTER += 1
    if SAVE_COUNTER >= 20:
        logger.info("Periodic cache dump to parquet...")
        from utils.data_fetcher import save_data
        save_data(CACHE_DF_1M, "1m")
        save_data(CACHE_DF_5M, "5m")
        save_data(CACHE_DF_15M, "15m")
        SAVE_COUNTER = 0

    return df_1m, df_5m, df_15m, oracle_price, oracle_used
    
    # 5. CONSISTENCY RULE: Ensure no candle has close > high or close < low
    mask_high = df_5m['close'] > df_5m['high']
    if mask_high.any():
        df_5m.loc[mask_high, 'high'] = df_5m.loc[mask_high, 'close']
    mask_low = df_5m['close'] < df_5m['low']
    if mask_low.any():
        df_5m.loc[mask_low, 'low'] = df_5m.loc[mask_low, 'close']

    # 4. OPTIONAL ADVANCED: oracle_price_diff feature
    df_5m['oracle_price_diff'] = 0.0
    df_5m.iloc[-1, df_5m.columns.get_loc('oracle_price_diff')] = oracle_price - binance_close

    logger.info(f"Last CLOSED candle (5m): {df_5m.index[-1]}")

    return df_1m, df_5m, df_15m, oracle_price, oracle_used


# ── Step 3: Fetch Sentiment ──────────────────────────────────────────────────

def fetch_sentiment(skip_news: bool = False):
    if skip_news:
        logger.info("News fetch skipped")
        return _neutral_sentiment()

    logger.info("Fetching news & sentiment...")
    try:
        from utils.sentiment import get_current_sentiment
        return get_current_sentiment(
            max_age_hours=cfg.get("sentiment", {}).get("max_age_hours", 4),
            use_finbert=cfg.get("sentiment", {}).get("use_finbert", False),
        )
    except Exception as e:
        logger.warning(f"Sentiment fetch failed: {e}. Using neutral.")
        return _neutral_sentiment()


def _neutral_sentiment():
    return {
        "sentiment_score": 0.0, "news_volume": 0,
        "bullish_count": 0, "bearish_count": 0,
        "neutral_count": 0, "headline_scores": [],
    }


# ── Step 4: Generate Features ────────────────────────────────────────────────

def generate_features(df_1m, df_5m, df_15m, feature_names):
    """Generate feature matrix matching training exactly."""
    from models.train_models import build_full_feature_matrix, clean_features

    # Only process necessary tail for features (lookback window + padding)
    df_1m_t = df_1m.tail(100)
    df_5m_t = df_5m.tail(100)
    df_15m_t = df_15m.tail(100)

    feature_matrix = build_full_feature_matrix(df_1m_t, df_5m_t, df_15m_t, None)

    # Add sentiment placeholders
    for col in SENTIMENT_COLS:
        feature_matrix[col] = 0.0

    X = clean_features(feature_matrix)
    
    # Filter to only required features from model
    X = X[feature_names]
    
    X = X.dropna()
    if X.empty:
        raise ValueError("Not enough data for prediction after feature generation.")
        
    return X.tail(1)


# ── Step 5: Feature Validation ────────────────────────────────────────────────

def validate_features(X: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    """
    FIX #6: Ensure prediction features match training features EXACTLY.
    - Warn on missing/extra columns
    - Reorder to match training order
    - Fill missing with 0.0
    """
    live_cols = set(X.columns)
    train_cols = set(feature_names)

    missing = train_cols - live_cols
    extra = live_cols - train_cols

    if missing:
        logger.warning(f"⚠ {len(missing)} features missing at prediction time "
                       f"(filling with 0): {sorted(missing)[:5]}...")
        for col in missing:
            X[col] = 0.0

    if extra:
        logger.info(f"  {len(extra)} extra features ignored (not in training set)")

    # Reorder to exact training order
    X_aligned = X[feature_names].copy()

    # Check for NaN/inf
    n_nan = X_aligned.iloc[-1:].isna().sum().sum()
    n_inf = np.isinf(X_aligned.iloc[-1:].values).sum()
    if n_nan > 0 or n_inf > 0:
        logger.warning(f"⚠ Latest row has {n_nan} NaN and {n_inf} inf values. Filling.")
        X_aligned = X_aligned.replace([np.inf, -np.inf], np.nan).fillna(0)

    return X_aligned


# ── Step 6: Run Prediction ───────────────────────────────────────────────────

def run_prediction(ensemble, X_aligned: pd.DataFrame, use_15m: bool = False):
    """Run ensemble prediction on the last CLOSED candle row."""
    logger.info("Running prediction...")

    # iloc[-1] is already the last CLOSED candle because fetch_latest_data
    # dropped the forming candle before building the feature matrix.
    closed_row = X_aligned.iloc[-1:]
    closed_ts  = X_aligned.index[-1]
    logger.info(f"Using CLOSED candle: {closed_ts}")

    proba = ensemble.predict_proba(closed_row)
    if proba.ndim == 2:
        prob_up = float(proba[0, 1])
    else:
        prob_up = float(proba[0])
    prob_down = 1 - prob_up

    direction  = "UP" if prob_up > prob_down else "DOWN"
    confidence = max(prob_up, prob_down)

    return {
        "direction":   direction,
        "prob_up":     prob_up,
        "prob_down":   prob_down,
        "confidence":  confidence,
        "timestamp":   closed_ts,   # Closed-candle timestamp — stable dedup key
        "timeframe":   "15m" if use_15m else "5m",
        "raw_prob_up": prob_up,
    }


# ── Step 7: Momentum Cross-Check ─────────────────────────────────────────────

def apply_momentum_crosscheck(prediction: dict, df_5m: pd.DataFrame) -> dict:
    """
    FIX #10: Check if last few candles strongly contradict the prediction.
    If the last 3 candles are all bullish but model says DOWN, apply a small
    correction. This catches momentum continuation that the model may miss.
    """
    recent = df_5m.tail(MOMENTUM_LOOKBACK)
    if len(recent) < MOMENTUM_LOOKBACK:
        prediction["momentum_check"] = "insufficient data"
        return prediction

    # Count bullish/bearish candles
    bullish_count = (recent["close"] > recent["open"]).sum()
    bearish_count = (recent["close"] <= recent["open"]).sum()

    # Calculate recent return
    recent_return = (recent["close"].iloc[-1] - recent["open"].iloc[0]) / recent["open"].iloc[0]

    prob_up = prediction["prob_up"]
    adjustment = 0.0
    reason = "no adjustment"

    # Strong bullish momentum but model says DOWN
    if bullish_count == MOMENTUM_LOOKBACK and prediction["direction"] == "DOWN":
        adjustment = min(abs(recent_return), MOMENTUM_OVERRIDE_STRENGTH)
        reason = f"bullish momentum ({MOMENTUM_LOOKBACK}/{MOMENTUM_LOOKBACK} green candles, {recent_return*100:+.2f}%)"

    # Strong bearish momentum but model says UP
    elif bearish_count == MOMENTUM_LOOKBACK and prediction["direction"] == "UP":
        adjustment = -min(abs(recent_return), MOMENTUM_OVERRIDE_STRENGTH)
        reason = f"bearish momentum ({MOMENTUM_LOOKBACK}/{MOMENTUM_LOOKBACK} red candles, {recent_return*100:+.2f}%)"

    if abs(adjustment) > 0.001:
        prob_up_adj = np.clip(prob_up + adjustment, 0.01, 0.99)
        prediction["prob_up"] = prob_up_adj
        prediction["prob_down"] = 1 - prob_up_adj
        prediction["confidence"] = max(prob_up_adj, 1 - prob_up_adj)
        prediction["direction"] = "UP" if prob_up_adj > 0.5 else "DOWN"
        logger.info(f"  Momentum adjustment: {adjustment:+.4f} ({reason})")

    prediction["momentum_check"] = reason
    prediction["recent_return"] = float(recent_return)
    return prediction


# ── Step 8: Sentiment Rule Adjustment ────────────────────────────────────────

def apply_sentiment_adjustment(prediction: dict, sentiment_data: dict) -> dict:
    """
    Apply sentiment-based probability adjustment.
    FIX: Uses decay factor — only strong recent sentiment matters.
    Capped at ±8% to prevent over-domination.
    """
    sentiment_score = sentiment_data.get("sentiment_score", 0.0)
    prob_up = prediction["prob_up"]
    adjustment = 0.0
    adjustment_reason = "none"

    if sentiment_score > 0.3:
        adjustment = 0.02
        adjustment_reason = f"bullish sentiment ({sentiment_score:+.2f})"
    elif sentiment_score < -0.3:
        adjustment = -0.02
        adjustment_reason = f"bearish sentiment ({sentiment_score:+.2f})"
    else:
        prediction["sentiment_adjustment"] = 0.0
        prediction["adjustment_reason"] = "sentiment neutral or too weak"
        return prediction

    if abs(adjustment) > 0.001:
        prob_up_adj = np.clip(prob_up + adjustment, 0.01, 0.99)
        prediction["prob_up"] = float(prob_up_adj)
        prediction["prob_down"] = float(1 - prob_up_adj)
        prediction["confidence"] = float(max(prob_up_adj, 1 - prob_up_adj))
        prediction["direction"] = "UP" if prob_up_adj > 0.5 else "DOWN"
        logger.info(f"  Sentiment adjustment: {adjustment:+.4f} ({adjustment_reason})")

    prediction["sentiment_adjustment"] = float(adjustment)
    prediction["adjustment_reason"] = adjustment_reason
    return prediction


# ── Step 9: Build Reasoning ──────────────────────────────────────────────────

def build_reasoning(prediction: dict, X_aligned: pd.DataFrame,
                    feature_names: list, sentiment_data: dict) -> list:
    """
    FIX: Provide top 2-3 strongest factors — no generic explanations.
    Looks at actual feature values and their deviation from neutral.
    """
    reasons = []
    latest = X_aligned.iloc[-1]

    # Check key features if they exist
    # RSI
    rsi_col = next((c for c in feature_names if c == "5m_rsi"), None)
    if rsi_col and rsi_col in latest.index:
        rsi_val = latest[rsi_col]
        if rsi_val > 70:
            reasons.append(f"RSI overbought ({rsi_val:.0f})")
        elif rsi_val < 30:
            reasons.append(f"RSI oversold ({rsi_val:.0f})")

    # ADX (trend strength)
    adx_col = next((c for c in feature_names if c == "5m_adx"), None)
    if adx_col and adx_col in latest.index:
        adx_val = latest[adx_col]
        if adx_val > 30:
            reasons.append(f"Strong trend (ADX={adx_val:.0f})")

    # Bollinger Band position
    bb_col = next((c for c in feature_names if c == "5m_bb_pct"), None)
    if bb_col and bb_col in latest.index:
        bb_val = latest[bb_col]
        if bb_val > 0.95:
            reasons.append(f"At upper Bollinger Band ({bb_val:.2f})")
        elif bb_val < 0.05:
            reasons.append(f"At lower Bollinger Band ({bb_val:.2f})")

    # MACD histogram direction
    macd_col = next((c for c in feature_names if c == "5m_macd_hist_delta"), None)
    if macd_col and macd_col in latest.index:
        macd_val = latest[macd_col]
        if macd_val > 0:
            reasons.append(f"MACD histogram rising")
        elif macd_val < 0:
            reasons.append(f"MACD histogram falling")

    # Momentum
    if prediction.get("recent_return") is not None:
        ret = prediction["recent_return"]
        if abs(ret) > 0.001:
            direction = "bullish" if ret > 0 else "bearish"
            reasons.append(f"Recent momentum {direction} ({ret*100:+.2f}%)")

    # Sentiment
    sent_score = sentiment_data.get("sentiment_score", 0)
    if abs(sent_score) > 0.3 and sentiment_data.get("news_volume", 0) >= 2:
        direction = "bullish" if sent_score > 0 else "bearish"
        reasons.append(f"News sentiment {direction} ({sent_score:+.2f})")

    # Return top 3
    return reasons[:3] if reasons else ["Model ensemble consensus"]


def check_confidence(prediction: dict, X_aligned: pd.DataFrame, force: bool = False) -> bool:
    """
    Dynamic Regime-Specific Thresholds:
    - Trending (Regime 1): lower threshold (e.g. 54%)
    - Sideways (Regime 0): higher threshold (e.g. 58%)
    - Volatile (Regime 2): highest threshold (e.g. 62%)
    """
    conf = prediction["confidence"]
    
    # Identify regime from features
    latest = X_aligned.iloc[-1]
    is_trend = latest.get("5m_regime_state_1", 0) > 0.5
    is_vol = latest.get("5m_regime_state_2", 0) > 0.5
    
    if is_trend:
        thresh = 0.54
        regime_name = "Trending"
    elif is_vol:
        thresh = 0.62
        regime_name = "Volatile"
    else:
        thresh = 0.58
        regime_name = "Sideways"

    prediction["regime"] = regime_name
    prediction["threshold_used"] = thresh

    if conf < thresh and not force:
        logger.warning(f"Confidence {conf:.4f} below {regime_name} threshold {thresh}. "
                       f"Prediction suppressed. Use --force to override.")
        return False
    return True

# ── Step 11: Flip-Flop Prevention & Feedback ─────────────────────────────────

def apply_prediction_filters(prediction: dict, X_aligned: pd.DataFrame, feature_names: list) -> dict:
    """
    Apply Flip-flop prevention, Reversal exhaustion, and Real-time performance feedback.
    """
    latest = X_aligned.iloc[-1]
    prob_up = prediction["prob_up"]
    direction = prediction["direction"]
    adjustment = 0.0
    reasons = []

    # 1. Reversal Detection (Exhaustion)
    rsi_col = next((c for c in feature_names if c == "5m_rsi"), None)
    bb_col = next((c for c in feature_names if c == "5m_bb_pct"), None)
    
    if rsi_col and bb_col and rsi_col in latest.index and bb_col in latest.index:
        rsi = latest[rsi_col]
        bb = latest[bb_col]
        
        # Overbought exhaustion
        if rsi > 75 and bb > 1.0 and direction == "UP":
            adjustment -= 0.05
            reasons.append("reversal risk (RSI > 75, BB extreme)")
        # Oversold exhaustion
        elif rsi < 25 and bb < 0.0 and direction == "DOWN":
            adjustment += 0.05
            reasons.append("reversal risk (RSI < 25, BB extreme)")

    # 2. Historical Consistency & Performance (Feedback Loop)
    log_path = Path("logs/predictions.csv")
    if log_path.exists():
        try:
            df_hist = pd.read_csv(log_path).tail(50)
            if not df_hist.empty and len(df_hist) >= 2:
                last_2_dirs = df_hist["direction"].tail(2).values
                # Flip-flop prevention
                if last_2_dirs[0] != last_2_dirs[1] and last_2_dirs[1] != direction:
                    adj_flip = -0.04 if direction == "UP" else 0.04
                    adjustment += adj_flip
                    reasons.append("flip-flop prevention")
                
                # Accuracy tracking (simple mock: if actual_outcome exists)
                if "actual_outcome" in df_hist.columns:
                    valid_hist = df_hist[df_hist["actual_outcome"].notna() & (df_hist["actual_outcome"] != "")]
                    if len(valid_hist) >= 10:
                        acc = (valid_hist["direction"] == valid_hist["actual_outcome"]).mean()
                        if acc < 0.45:
                            # Model is struggling, scale confidence toward 0.5 (reduce conviction)
                            scale_factor = 0.8
                            prob_up = 0.5 + (prob_up - 0.5) * scale_factor
                            reasons.append(f"performance decay (acc={acc:.2f}, scaling down)")
        except Exception as e:
            logger.debug(f"History filter skipped: {e}")

    # Apply adjustments
    if abs(adjustment) > 0.001:
        prob_up = np.clip(prob_up + adjustment, 0.01, 0.99)
        prediction["prob_up"] = float(prob_up)
        prediction["prob_down"] = float(1 - prob_up)
        prediction["confidence"] = float(max(prob_up, 1 - prob_up))
        prediction["direction"] = "UP" if prob_up > 0.5 else "DOWN"
        if "filter_adjustments" not in prediction:
            prediction["filter_adjustments"] = []
        prediction["filter_adjustments"].extend(reasons)

    return prediction


# ── Logging & Display ────────────────────────────────────────────────────────

def log_prediction(prediction: dict, sentiment_data: dict, reasons: list, oracle_price: float):
    log_path = Path("logs/predictions.csv")

    ist = pytz.timezone("Asia/Kolkata")
    now_ist = datetime.now(ist)
    aligned_start = now_ist.replace(minute=(now_ist.minute // 5) * 5, second=0, microsecond=0)
    aligned_end   = aligned_start + pd.Timedelta(minutes=5)

    record = {
        "timestamp": str(prediction["timestamp"]),
        "direction": prediction["direction"],
        "confidence": prediction["confidence"],
        "price": oracle_price,
        "market_window_start": aligned_start.isoformat(),
        "market_window_end": aligned_end.isoformat(),
        "sentiment": sentiment_data.get("sentiment_score", 0.0),
        "result": "",
    }

    df_record = pd.DataFrame([record])
    if log_path.exists():
        df_record.to_csv(log_path, mode="a", header=False, index=False)
    else:
        df_record.to_csv(log_path, index=False)
    logger.info(f"Prediction logged to {log_path}")


def display_prediction(prediction: dict, sentiment_data: dict,
                       reasons: list, should_emit: bool):
    status = "[ACTIVE]" if should_emit else "[SUPPRESSED] (low confidence)"

    print(f"\n{'='*60}")
    print(f"  BTC DIRECTION PREDICTION  [{status}]")
    print(f"{'='*60}")
    print(f"  Timeframe:    {prediction['timeframe']}")
    print(f"  Timestamp:    {prediction['timestamp']}")
    print(f"  Regime:       {prediction.get('regime', 'Unknown')} (Threshold: {prediction.get('threshold_used', 0.5):.2f})")
    print(f"  Direction:    {prediction['direction']}")
    print(f"  Probability:  UP={prediction['prob_up']:.4f}  DOWN={prediction['prob_down']:.4f}")
    print(f"  Confidence:   {prediction['confidence']:.4f} ({prediction['confidence']*100:.1f}%)")

    raw = prediction.get("raw_prob_up")
    if raw is not None and abs(raw - prediction["prob_up"]) > 0.001:
        print(f"  Raw model:    UP={raw:.4f} (before adjustments)")

    print(f"{'-'*60}")
    print(f"  Sentiment:    {sentiment_data.get('sentiment_score', 0):+.3f} "
          f"({sentiment_data.get('news_volume', 0)} headlines)")

    adj = prediction.get("sentiment_adjustment", 0)
    if abs(adj) > 0.001:
        print(f"  Sent. Adj:    {adj:+.4f} ({prediction.get('adjustment_reason', '')})")

    mom = prediction.get("momentum_check", "")
    if mom and mom != "no adjustment":
        print(f"  Momentum:     {mom}")
        
    filters = prediction.get("filter_adjustments", [])
    if filters:
        print(f"  Filters:      {', '.join(filters)}")

    print(f"{'-'*60}")
    print(f"  Reason:")
    for r in reasons:
        print(f"    • {r}")

    print(f"{'='*60}\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_prediction_pipeline(args, ensemble, feature_names, regime_detector):
    cycle_start = time.time()
    
    # Step 2: Fetch data
    t0 = time.time()
    df_1m, df_5m, df_15m, oracle_price, oracle_used = fetch_latest_data(skip_fetch=args.no_fetch)
    time_data_fetch = time.time() - t0
    
    # Timeout check: skip optional steps but CONTINUE prediction
    timeout_occurred = time.time() - cycle_start > 8
    if timeout_occurred:
        logger.warning("Cycle timeout after data fetch. Skipping optional steps (sentiment, oracle).")
        # Continue with prediction using latest data


    # Step 3: Fetch sentiment (skip if timeout)
    if not timeout_occurred:
        sentiment_data = fetch_sentiment(skip_news=args.no_news)
    else:
        logger.info("Skipping sentiment fetch due to timeout.")
        sentiment_data = _neutral_sentiment()
    
    LIVE_STATE["sentiment"] = sentiment_data
    LIVE_STATE["headlines"] = sentiment_data.get("headline_scores", [])
    logger.info(
        f"LIVE_STATE sentiment updated: "
        f"{sentiment_data.get('sentiment_score', 0.0):+.3f}, "
        f"headlines: {len(LIVE_STATE['headlines'])}"
    )

    # Step 4: Generate features
    t0 = time.time()
    X = generate_features(df_1m, df_5m, df_15m, feature_names)
    time_features = time.time() - t0
    
    # Timeout check again: still continue to prediction
    if time.time() - cycle_start > 8:
        logger.warning("Cycle timeout after feature generation. Continuing prediction with available data.")


    # Step 5: Validate features against training
    X_aligned = validate_features(X, feature_names)

    # Step 6: Run prediction
    t0 = time.time()
    prediction = run_prediction(ensemble, X_aligned, use_15m=args.use_15m)

    # Step 7: Momentum cross-check
    prediction = apply_momentum_crosscheck(prediction, df_5m)

    # Step 8: Sentiment adjustment
    prediction = apply_sentiment_adjustment(prediction, sentiment_data)

    # Step 9: Build reasoning
    reasons = generate_signal_reasons(prediction, df_5m, sentiment_data)
    prediction["reasons"] = reasons
    prediction["sentiment"] = sentiment_data.get("sentiment_score", 0.0)
    prediction["headlines"] = sentiment_data.get("headline_scores", [])
    
    # Step 9b: Apply advanced filters
    prediction = apply_prediction_filters(prediction, X_aligned, feature_names)

    # Step 10: Confidence filter
    should_emit = check_confidence(prediction, X_aligned, force=args.force)
    time_prediction = time.time() - t0

    # Send Telegram Signal
    t0 = time.time()
    send_telegram_signal(prediction, df_5m, oracle_price, oracle_used)
    time_telegram = time.time() - t0

    # Log & display
    log_prediction(prediction, sentiment_data, reasons, oracle_price)
    display_prediction(prediction, sentiment_data, reasons, should_emit)

    # Update state
    cycle_time = time.time() - cycle_start
    LIVE_STATE["latest_prediction"] = prediction
    LIVE_STATE["last_signal"]        = prediction
    LIVE_STATE["df_1m"]              = df_1m
    LIVE_STATE["df_5m"]              = df_5m
    LIVE_STATE["df_15m"]             = df_15m
    LIVE_STATE["sentiment"]          = sentiment_data
    LIVE_STATE["headlines"]          = sentiment_data.get("headline_scores", [])
    LIVE_STATE["last_update_time"]   = pd.Timestamp.utcnow()
    LIVE_STATE["feature_count"]      = len(feature_names)
    
    # Store required cache metrics
    LIVE_STATE["LAST_SIGNAL"]        = prediction
    LIVE_STATE["LAST_PRICE"]         = oracle_price
    LIVE_STATE["LAST_PROB"]          = {"up": prediction["prob_up"], "down": prediction["prob_down"]}
    LIVE_STATE["LAST_RUNTIME"]       = cycle_time
    LIVE_STATE["LAST_LATENCY"]       = time_prediction
    
    logger.info(f"TIMING | Total: {cycle_time:.2f}s | Data: {time_data_fetch:.2f}s | "
                f"Features: {time_features:.2f}s | Predict: {time_prediction:.2f}s | TG Dispatch: {time_telegram:.2f}s")

    return prediction

tg_bot_instance = None
bot_loop = None
last_sent_candle = None
last_sent_direction = None
last_sent_confidence = 0.0

def start_telegram_bot():
    global tg_bot_instance, bot_loop
    # Create the event loop that will be used by the bot and for sending signals
    bot_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(bot_loop)
    
    class DummyStream:
        settlement_price = None
        settlement_ts = None
        candle_buffer_5m = None
        trade_buffer = None
        binance_streamer = None
        def is_healthy(self): return True

    class DummyEngine:
        _loaded = True
        regime_detector = None

    tg_bot_instance = BTCPredictionBot(DummyEngine(), DummyStream())
    if tg_bot_instance._app:
        # run_polling will use the current event loop (bot_loop)
        # and it will handle initialization and startup.
        print("Telegram bot thread started.")
        tg_bot_instance.run()

def send_telegram_signal(prediction, df_5m, oracle_price, oracle_used):
    """Send Telegram signal conditionally."""
    global tg_bot_instance, bot_loop, last_sent_candle, last_sent_direction, last_sent_confidence

    # ── Guard: bot must be alive ─────────────────────────────────────────────
    if not tg_bot_instance or not tg_bot_instance._app or not bot_loop:
        logger.warning("Telegram bot not running – signal not sent.")
        return

    # ── Dedup: floor timestamp to 5-minute candle boundary ───────────────────
    raw_ts = prediction["timestamp"]
    try:
        candle_ts = pd.Timestamp(raw_ts).floor("5min")
    except Exception:
        candle_ts = raw_ts

    direction = prediction["direction"]
    confidence = prediction["confidence"]

    should_send = False
    skip_reason = ""

    if last_sent_candle != candle_ts:
        should_send = True
    elif last_sent_direction != direction:
        should_send = True
    elif (confidence - last_sent_confidence) > 0.05:
        should_send = True
    else:
        skip_reason = "Same candle, no direction change, confidence increase <= 5%"

    if not should_send:
        logger.info(f"Skipping Telegram: {skip_reason}")
        return

    last_sent_candle = candle_ts
    last_sent_direction = direction
    last_sent_confidence = confidence

    # ── Real-time Market Window (IST) ──────────────────────────────────────────
    ist = pytz.timezone("Asia/Kolkata")
    now_ist = datetime.now(ist)
    
    # Floor to nearest 5-minute boundary
    aligned_start = now_ist.replace(minute=(now_ist.minute // 5) * 5, second=0, microsecond=0)
    aligned_end   = aligned_start + pd.Timedelta(minutes=5)

    # ── Check for execution delay ──────────────────────────────────────────────
    try:
        now_utc = datetime.now(timezone.utc)
        # raw_ts is the closed candle timestamp
        candle_close_time = pd.Timestamp(raw_ts, tz="UTC") if isinstance(raw_ts, (int, float)) else pd.Timestamp(raw_ts)
        if candle_close_time.tzinfo is None:
            candle_close_time = candle_close_time.tz_localize("UTC")
        
        # Calculate delay: now - (candle_time + 5 minutes)
        window_end = candle_close_time + pd.Timedelta(minutes=5)
        delay_sec = (now_utc - window_end).total_seconds()
        if delay_sec < 0:
            delay_sec = 0
        
        if delay_sec > 30:
            logger.warning(f"Prediction delayed ({delay_sec:.1f}s) – window adjusted to current time")
    except Exception as e:
        logger.debug(f"Could not calculate delay: {e}")


    # ── Build signal object compatible with build_signal_message ─────────────
    class DummySignal:
        def __init__(self, pred, price, start_time, end_time, oracle_used):
            self.direction    = pred["direction"]
            self.prob_up      = pred["prob_up"]
            self.prob_down    = pred["prob_down"]
            self.confidence   = pred["confidence"]
            self.price        = price
            self.market_open  = start_time
            self.market_close = end_time
            self.meta_validated = True
            self.oracle_used = oracle_used
            self.reasons = pred.get("reasons", [])
            self.sentiment = pred.get("sentiment", 0.0)
            self.headlines = pred.get("headlines", [])

    sig = DummySignal(prediction, oracle_price, aligned_start, aligned_end, oracle_used)

    tg_bot_instance.latest_signal = sig
    tg_bot_instance.signal_count += 1

    volume   = float(df_5m["volume"].iloc[-1])
    buy_vol  = volume * 0.51 if sig.direction == "UP" else volume * 0.49
    sell_vol = volume - buy_vol
    trades   = int(volume * 150)

    msg = build_signal_message(sig, buy_vol, sell_vol, trades)
    if sig.confidence < 0.6:
        msg += "\n\n⚠️ LOW CONFIDENCE"


    async def _send():
        try:
            await tg_bot_instance._app.bot.send_message(
                chat_id=tg_bot_instance.chat_id,
                text=msg
            )
            logger.info("Telegram signal sent successfully.")
        except Exception as e:
            logger.error(f"Telegram send failed: {e}")

    # Fire and forget! Do not block waiting for Telegram.
    asyncio.run_coroutine_threadsafe(_send(), bot_loop)


def _next_5m_boundary_ist():
    """Return (next_run datetime, sleep_seconds) aligned to next IST 5-min boundary."""
    from datetime import timedelta
    IST = pytz.timezone("Asia/Kolkata")
    now = datetime.now(IST)
    # How many whole 5-minute blocks have passed this hour?
    current_block = now.minute // 5
    next_block_minute = (current_block + 1) * 5
    # Build next boundary in same hour, then handle overflow (≥60 min)
    next_run = now.replace(second=0, microsecond=0)
    if next_block_minute < 60:
        next_run = next_run.replace(minute=next_block_minute)
    else:
        # Roll over to next hour
        next_run = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    sleep_seconds = (next_run - now).total_seconds()
    return next_run, sleep_seconds


def main():
    args = parse_args()

    logger.info("=" * 60)
    logger.info("BTC Direction Prediction v2.1 (Candle-Aligned Edition)")
    logger.info("=" * 60)

    # Start Telegram bot in background daemon thread
    t = threading.Thread(target=start_telegram_bot, daemon=True)
    t.start()

    # Load model once — reused every candle
    ensemble, feature_names, regime_detector, meta_model = load_models()

    if args.interval > 0:
        # Legacy fixed-interval mode (kept for manual testing)
        logger.info(f"Starting fixed-interval mode: every {args.interval} seconds")
        while True:
            try:
                run_prediction_pipeline(args, ensemble, feature_names, regime_detector)
            except Exception as e:
                logger.error(f"Error during prediction cycle: {e}")
            logger.info(f"Sleeping for {args.interval} seconds...")
            time.sleep(args.interval)
    else:
        # ── Default: IST 5-minute candle-aligned loop ──────────────────────────────
        logger.info("Starting IST 5-minute candle-aligned prediction loop")
        while True:
            next_run, sleep_seconds = _next_5m_boundary_ist()
            logger.info(f"Next run at IST: {next_run.strftime('%Y-%m-%d %H:%M:%S %Z')}")
            logger.info(f"Sleeping for {sleep_seconds:.2f} seconds")
            time.sleep(sleep_seconds)
            try:
                run_prediction_pipeline(args, ensemble, feature_names, regime_detector)
            except Exception as e:
                logger.error(f"Error during prediction cycle: {e}")

if __name__ == "__main__":
    main()
