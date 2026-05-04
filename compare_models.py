"""
BTC Model Comparison — OLD (models/) vs NEW (models_v2/)
=========================================================
- Builds features ONCE, aligns to each model's feature set
- Runs BOTH models simultaneously
- Sends signals to TWO separate Telegram bots (from .env)
- Uses model AUC as display name

Usage:
    python compare_models.py
"""
import os
import sys
import json
import joblib
import logging
import requests
from pathlib import Path
import numpy as np
import pandas as pd
from dotenv import load_dotenv

# ── Bootstrap ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
os.environ["PYTHONIOENCODING"] = "utf-8"

load_dotenv(ROOT / ".env")

from utils.logger import setup_logging
from config import load_config, get_config

load_config()
cfg = get_config()
setup_logging("INFO", "logs/system.log")
logger = logging.getLogger(__name__)

SENTIMENT_COLS = [
    "sentiment_score", "news_volume", "bullish_ratio",
    "bearish_ratio", "sentiment_abs", "has_news",
]

# ── Telegram config from .env ─────────────────────────────────────────────────
OLD_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OLD_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

NEW_BOT_TOKEN = os.getenv("NEW_TELEGRAM_BOT_TOKEN")
NEW_CHAT_ID = os.getenv("NEW_TELEGRAM_CHAT_ID")


def send_telegram(bot_token: str, chat_id: str, message: str):
    """Send message via Telegram Bot API. Silently fails if creds missing."""
    if not bot_token or not chat_id:
        return False
    try:
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        resp = requests.post(url, json={
            "chat_id": chat_id,
            "text": message,
            "parse_mode": "HTML",
        }, timeout=10)
        return resp.status_code == 200
    except Exception as e:
        logger.warning(f"Telegram send failed: {e}")
        return False


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model_and_features(model_dir: str):
    """Load ensemble model and feature names from a directory."""
    model_path = Path(model_dir)

    # Try ensemble_model.joblib first, then model.pkl
    ensemble_file = model_path / "ensemble_model.joblib"
    model_pkl = model_path / "model.pkl"

    if ensemble_file.exists():
        ensemble = joblib.load(ensemble_file)
    elif model_pkl.exists():
        ensemble = joblib.load(model_pkl)
    else:
        raise FileNotFoundError(f"No model found in {model_dir}")

    feature_names = joblib.load(model_path / "feature_names.joblib")
    return ensemble, feature_names


def load_model_auc(model_dir: str) -> float:
    """Load AUC from metrics.json or training report."""
    # Try metrics.json first
    metrics_path = Path(model_dir) / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            return round(json.load(f).get("auc", 0), 4)

    # Fallback: training reports
    report_map = {
        "models": "logs/training_report.json",
        "models_v2": "logs/training_report_v2.json",
    }
    report_path = report_map.get(model_dir)
    if report_path and Path(report_path).exists():
        with open(report_path) as f:
            return round(json.load(f).get("mean_auc", 0), 4)

    return 0.0


# ── Data & Features ──────────────────────────────────────────────────────────

def load_latest_data():
    """Load latest data from parquet files (tail only for speed)."""
    from utils.data_loader import _normalize_columns, _parse_timestamps, _validate_ohlcv

    dfs = {}
    for tf in ["1m", "5m", "15m"]:
        path = Path("data") / f"btc_{tf}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
        df = pd.read_parquet(path)
        df = df.tail(500)  # Only need recent data
        df = _normalize_columns(df)
        df = _parse_timestamps(df)
        df = _validate_ohlcv(df, name=tf)
        dfs[tf] = df

    return dfs["1m"], dfs["5m"], dfs["15m"]


def build_features_once(df_1m, df_5m, df_15m):
    """Build features ONE TIME — returns full cleaned feature matrix (last row)."""
    from models.train_models import build_full_feature_matrix, clean_features

    feature_matrix = build_full_feature_matrix(
        df_1m.tail(200), df_5m.tail(200), df_15m.tail(200), None
    )

    # Add sentiment placeholders
    for col in SENTIMENT_COLS:
        feature_matrix[col] = 0.0

    X = clean_features(feature_matrix)
    return X


def align_features(X: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    """STRICT alignment: reindex to model's expected features, fill missing with 0."""
    X_aligned = X.reindex(columns=feature_names, fill_value=0.0)
    X_aligned = X_aligned[feature_names].astype("float32")

    # Clean any residual inf/nan
    arr = X_aligned.values
    bad = ~np.isfinite(arr)
    if bad.any():
        arr[bad] = 0.0

    return X_aligned.tail(1)


def run_model(ensemble, X_row):
    """Run prediction on a single row, handling XGBoost feature name mismatches."""
    preds = {}

    for name, m in ensemble.base_models.items():
        base = getattr(m, "base_model", m)
        try:
            # 🔥 CRITICAL FIX HERE
            raw_prob = base.predict_proba(
                X_row,
                validate_features=False   # <<< THIS FIXES YOUR ERROR
            )[:, 1]
        except TypeError:
            # fallback for models without this arg (or using numpy array)
            raw_prob = base.predict_proba(X_row.values)[:, 1]
            
        # Apply calibration
        if hasattr(m, "transform_fn"):
            preds[name] = m.transform_fn(raw_prob)
        else:
            preds[name] = raw_prob

    # Stacked Ensemble combination
    avg_prob = np.zeros(len(X_row))
    for i, n in enumerate(ensemble.names):
        avg_prob += ensemble.weights[i] * preds[n]
        
    stack_features = []
    for m_name in ["xgboost", "lightgbm", "random_forest", "logistic_regression"]:
        stack_features.append(preds.get(m_name, np.zeros(len(X_row))))
    stack_features.append(np.abs(avg_prob - 0.5))
    stack_features.append(np.maximum(avg_prob, 1 - avg_prob))
    stack_features.append(preds.get("xgboost", np.zeros(len(X_row))) - preds.get("lightgbm", np.zeros(len(X_row))))
    
    X_stack = np.column_stack(stack_features)
    final_proba = float(ensemble.meta_learner.predict_proba(X_stack)[0, 1])

    direction = "UP" if final_proba > 0.5 else "DOWN"
    confidence = final_proba if final_proba > 0.5 else 1 - final_proba

    return direction, confidence, final_proba


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"\n{'='*60}")
    print(f"  BTC MODEL COMPARISON")
    print(f"  OLD (models/) vs NEW (models_v2/)")
    print(f"{'='*60}\n")

    # Check both directories exist
    old_exists = (
        Path("models/ensemble_model.joblib").exists() or
        Path("models/model.pkl").exists()
    )
    new_exists = (
        Path("models_v2/ensemble_model.joblib").exists() or
        Path("models_v2/model.pkl").exists()
    )

    if not old_exists:
        print("❌ OLD MODEL not found in models/")
        return

    if not new_exists:
        print("❌ NEW MODEL not found in models_v2/")
        print("   Run: python train_full.py")
        return

    # ── Load models ───────────────────────────────────────────────────────
    print("Loading OLD model (models/)...")
    old_ensemble, old_features = load_model_and_features("models")
    print(f"  Features: {len(old_features)}")

    print("Loading NEW model (models_v2/)...")
    new_ensemble, new_features = load_model_and_features("models_v2")
    print(f"  Features: {len(new_features)}")

    # ── Load AUC for naming ───────────────────────────────────────────────
    old_auc = load_model_auc("models")
    new_auc = load_model_auc("models_v2")
    old_name = f"MODEL_AUC_{old_auc}"
    new_name = f"MODEL_AUC_{new_auc}"

    print(f"\n  {old_name} (models/)")
    print(f"  {new_name} (models_v2/)")

    # ── Load latest data ──────────────────────────────────────────────────
    print("\nLoading latest market data...")
    df_1m, df_5m, df_15m = load_latest_data()
    latest_price = float(df_5m.iloc[-1]["close"])
    latest_ts = df_5m.index[-1]
    print(f"  Latest candle: {latest_ts}")
    print(f"  Latest price:  ${latest_price:,.2f}")

    # ── Build features ONCE ───────────────────────────────────────────────
    print("\nBuilding features (ONCE)...")
    X_full = build_features_once(df_1m, df_5m, df_15m)
    print(f"  Raw features: {X_full.shape[1]}")

    # ── STRICT alignment to each model ────────────────────────────────────
    X_old = align_features(X_full, old_features)
    X_new = align_features(X_full, new_features)
    print(f"  OLD aligned: {X_old.shape[1]} features")
    print(f"  NEW aligned: {X_new.shape[1]} features")

    # ── Run BOTH models ───────────────────────────────────────────────────
    # ── Add Debug Output (Optional but good) ──────────────────────────────
    print(f"OLD expects: {len(old_features)}")
    print(f"NEW expects: {len(new_features)}")
    print(f"Input shape: {X_full.shape}")

    # ── Run BOTH models ───────────────────────────────────────────────────
    old_dir, old_conf, old_proba = run_model(old_ensemble, X_old)
    new_dir, new_conf, new_proba = run_model(new_ensemble, X_new)

    # Reconstruct prob_up and prob_down to keep existing output unchanged
    old_up, old_down = old_proba, 1 - old_proba
    new_up, new_down = new_proba, 1 - new_proba

    # ── Display results (existing format preserved) ───────────────────────
    print(f"\n{'='*60}")
    print(f"  COMPARISON RESULTS")
    print(f"{'='*60}")
    print(f"  Latest Price: ${latest_price:,.2f}")
    print(f"  Candle Time:  {latest_ts}")
    print(f"{'─'*60}")

    print(f"\n  {old_name} → {old_dir} | Confidence: {old_conf*100:.1f}%")
    print(f"    P(UP):   {old_up:.4f}")
    print(f"    P(DOWN): {old_down:.4f}")

    print(f"\n  {new_name} → {new_dir} | Confidence: {new_conf*100:.1f}%")
    print(f"    P(UP):   {new_up:.4f}")
    print(f"    P(DOWN): {new_down:.4f}")

    # ── Comparison ────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    if old_dir == new_dir:
        print(f"  ✅ AGREEMENT: Both models predict {old_dir}")
        diff = abs(old_conf - new_conf)
        if new_conf > old_conf:
            print(f"  📈 NEW model is more confident by {diff*100:.1f}%")
        elif old_conf > new_conf:
            print(f"  📉 OLD model is more confident by {diff*100:.1f}%")
        else:
            print(f"  🔄 Same confidence level")
    else:
        print(f"  ⚠️  DISAGREEMENT:")
        print(f"     {old_name}: {old_dir} ({old_conf*100:.1f}%)")
        print(f"     {new_name}: {new_dir} ({new_conf*100:.1f}%)")

    print(f"{'='*60}")

    # ── Telegram: send to BOTH bots ───────────────────────────────────────
    old_msg = (
        f"📊 <b>{old_name}</b>\n"
        f"Direction: <b>{old_dir}</b>\n"
        f"Confidence: {old_conf*100:.1f}%\n"
        f"P(UP): {old_up:.4f} | P(DOWN): {old_down:.4f}\n"
        f"Price: ${latest_price:,.2f}\n"
        f"Time: {latest_ts}"
    )
    new_msg = (
        f"📊 <b>{new_name}</b>\n"
        f"Direction: <b>{new_dir}</b>\n"
        f"Confidence: {new_conf*100:.1f}%\n"
        f"P(UP): {new_up:.4f} | P(DOWN): {new_down:.4f}\n"
        f"Price: ${latest_price:,.2f}\n"
        f"Time: {latest_ts}"
    )

    # OLD bot → existing channel
    if send_telegram(OLD_BOT_TOKEN, OLD_CHAT_ID, old_msg):
        print("  📤 Sent OLD model signal to Telegram")
    else:
        print("  ⚠️  OLD bot: not sent (check .env)")

    # NEW bot → new channel
    if send_telegram(NEW_BOT_TOKEN, NEW_CHAT_ID, new_msg):
        print("  📤 Sent NEW model signal to Telegram")
    else:
        print("  ⚠️  NEW bot: not sent (check .env NEW_TELEGRAM_BOT_TOKEN)")

    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
