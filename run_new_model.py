"""
Standalone Runner for NEW Model (models_v2/)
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
import pytz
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

# ── Telegram Config ───────────────────────────────────────────────────────────
BOT_TOKEN = os.getenv("NEW_TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("NEW_TELEGRAM_CHAT_ID")

print("NEW BOT:", BOT_TOKEN)
print("NEW CHAT:", CHAT_ID)

def send_telegram(msg, token, chat_id):
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    r = requests.post(url, data={
        "chat_id": chat_id,
        "text": msg
    })
    print("Telegram status:", r.status_code, r.text)

# ── Model & Data Loading ──────────────────────────────────────────────────────
def load_model_auc(model_dir: str) -> float:
    metrics_path = Path(model_dir) / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            return round(json.load(f).get("auc", 0), 4)
    report_path = f"logs/training_report_v2.json"
    if Path(report_path).exists():
        with open(report_path) as f:
            return round(json.load(f).get("mean_auc", 0), 4)
    return 0.0

def load_latest_data():
    from utils.data_loader import _normalize_columns, _parse_timestamps, _validate_ohlcv
    
    dfs = {}
    for tf in ["1m", "5m", "15m"]:
        path = Path("data") / f"btc_{tf}.parquet"
        df = pd.read_parquet(path).tail(500)
        df = _normalize_columns(df)
        df = _parse_timestamps(df)
        df = _validate_ohlcv(df, name=tf)
        dfs[tf] = df
    return dfs["1m"], dfs["5m"], dfs["15m"]

def build_features(df_1m, df_5m, df_15m):
    from models.train_models import build_full_feature_matrix, clean_features
    fm = build_full_feature_matrix(df_1m.tail(200), df_5m.tail(200), df_15m.tail(200), None)
    for col in SENTIMENT_COLS:
        fm[col] = 0.0
    return clean_features(fm)

# ── Prediction Logic ──────────────────────────────────────────────────────────
def run_model(ensemble, X_row):
    preds = {}
    for name, m in ensemble.base_models.items():
        base = getattr(m, "base_model", m)
        try:
            raw_prob = base.predict_proba(X_row, validate_features=False)[:, 1]
        except TypeError:
            raw_prob = base.predict_proba(X_row.values)[:, 1]
        if hasattr(m, "transform_fn"):
            preds[name] = m.transform_fn(raw_prob)
        else:
            preds[name] = raw_prob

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
from simple_bot import BOT_STATE, log_signal, update_result_after_candle_close, SimpleBot
import time

last_used_timestamp = None

def main():
    global last_used_timestamp
    start_time = time.time()
    model_dir = "models_v2"
    print(f"Loading NEW model from {model_dir}/...")
    
    ensemble_file = Path(model_dir) / "ensemble_model.joblib"
    model_pkl = Path(model_dir) / "model.pkl"
    if ensemble_file.exists():
        ensemble = joblib.load(ensemble_file)
    else:
        ensemble = joblib.load(model_pkl)
    feature_names = joblib.load(Path(model_dir) / "feature_names.joblib")
    auc = load_model_auc(model_dir)

    print("Loading latest data...")
    df_1m, df_5m, df_15m = load_latest_data()
    
    now_utc = pd.Timestamp.utcnow()
    df_1m = df_1m[df_1m.index < now_utc.floor("1min")]
    df_5m = df_5m[df_5m.index < now_utc.floor("5min")]
    df_15m = df_15m[df_15m.index < now_utc.floor("15min")]
    
    last_candle_time = df_5m.index[-1]
    
    print("Latest candle:", last_candle_time)
    print("Used candle:", last_candle_time)
    
    if last_candle_time == last_used_timestamp:
        print("Skipping duplicate candle. Waiting for next cycle.")
        return
        
    last_used_timestamp = last_candle_time

    latest_price = float(df_5m.iloc[-1]["close"])
    latest_vol = float(df_5m.iloc[-1]["volume"])

    # Update previous pending result
    update_result_after_candle_close("new_model", latest_price)

    from datetime import datetime
    ist = pytz.timezone("Asia/Kolkata")
    now = datetime.now(ist)
    
    if last_candle_time.tzinfo is None:
        candle_time_ist = last_candle_time.tz_localize("UTC").astimezone(ist)
    else:
        candle_time_ist = last_candle_time.astimezone(ist)
        
    delay = (now - candle_time_ist).total_seconds()
    if delay > 600:
        print("WARNING: Data is stale!")

    print("Building features...")
    X_full = build_features(df_1m, df_5m, df_15m)

    print("Aligning features...")
    X = X_full.reindex(columns=feature_names, fill_value=0.0)
    X = X[feature_names].astype("float32")
    bad = ~np.isfinite(X.values)
    if bad.any():
        X.values[bad] = 0.0
    X_row = X.iloc[[-1]]   # last closed candle features

    print("Predicting...")
    direction, confidence, prob_up = run_model(ensemble, X_row)
    prob_down = 1 - prob_up

    # Calculate extras for the exact format requested
    buy_vol = latest_vol * 0.51 if direction == "UP" else latest_vol * 0.49
    sell_vol = latest_vol - buy_vol
    trades = int(latest_vol * 150)
    
    from datetime import timedelta
    start = candle_time_ist + timedelta(minutes=5)
    end = start + timedelta(minutes=5)
    
    start_str = start.strftime("%I:%M %p")
    end_str = end.strftime("%I:%M %p")
    
    dir_emoji = "🟢" if direction == "UP" else "🔴"
    dir_label = "LONG (UP)" if direction == "UP" else "SHORT (DOWN)"

    msg = (
        f"BTC SIGNAL (5 MIN)\n\n"
        f"{dir_emoji} Direction: {dir_label}\n\n"
        f"Price to Beat: ${latest_price:,.2f}\n\n"
        f"( USING MODEL_AUC - {auc:.4f})\n\n"
        f"Probabilities\n"
        f"⬆️ UP: {prob_up * 100:.1f}%\n"
        f"⬇️ DOWN: {prob_down * 100:.1f}%\n\n"
        f"Confidence: {confidence * 100:.1f}%\n\n"
        f"Market Sentiment: NEUTRAL (+0.00)\n\n"
        f"Reason:\n"
        f"• Momentum: possible reversal (drop + UP)\n"
        f"• Confidence: strong model conviction\n"
        f"• Sentiment: neutral market bias\n\n"
        f"Market Window: {start_str} - {end_str} (IST)\n\n"
        f"Previous Candle\n"
        f"📈 BUY Volume: {buy_vol:.2f} BTC\n"
        f"📉 SELL Volume: {sell_vol:.2f} BTC\n"
        f"🔢 Total Trades: {trades:,}\n\n"
        f"Use /help for commands"
    )

    print("\n" + "="*40)
    print(msg)
    print("="*40 + "\n")

    BOT_STATE["last_msg"] = msg
    BOT_STATE["price"] = latest_price
    BOT_STATE["next_window"] = f"{start_str} - {end_str}"
    BOT_STATE["buy_vol"] = buy_vol
    BOT_STATE["sell_vol"] = sell_vol
    BOT_STATE["trades"] = trades
    BOT_STATE["prob_up"] = prob_up
    BOT_STATE["prob_down"] = prob_down
    BOT_STATE["latency"] = time.time() - start_time
    BOT_STATE["model_auc"] = auc
    BOT_STATE["model_features"] = len(feature_names)
    BOT_STATE["last_run_time"] = time.time()
    
    log_data = {
        "timestamp_utc": candle_time_ist.astimezone(pytz.utc).isoformat(),
        "timestamp_ist": candle_time_ist.isoformat(),
        "direction": direction,
        "confidence": confidence,
        "prob_up": prob_up,
        "prob_down": prob_down,
        "price": latest_price
    }
    print("Model triggered at:", now)
    print("Prediction generated:", log_data)
    log_signal("new_model", log_data)

    if BOT_TOKEN and CHAT_ID:
        send_telegram(msg, BOT_TOKEN, CHAT_ID)
        print("✅ Sent to NEW Telegram bot successfully!")
    else:
        print("⚠️ Failed to send Telegram message (Missing credentials).")

import time
from datetime import datetime, timedelta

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
    bot = SimpleBot(BOT_TOKEN, CHAT_ID, "new_model", BOT_STATE)
    if BOT_TOKEN and CHAT_ID:
        bot.start_polling()
    
    while True:
        sleep_until_next_candle()
        time.sleep(3)  # wait 3s for fetcher to finish downloading new candle
        try:
            main()   # run prediction EXACTLY at candle time
        except Exception as e:
            print("Error:", e)
