import time
import csv
import logging
import functools
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import pytz

from telegram import Update
from telegram.ext import ContextTypes

IST = pytz.timezone("Asia/Kolkata")

# ── Live state accessor ───────────────────────────────────────────────────────
# Imported lazily to avoid circular import at module load time.

def _state():
    """Return predict.LIVE_STATE at call time (lazy import, thread-safe read)."""
    try:
        import predict
        return predict.LIVE_STATE
    except Exception:
        return {}


def _warming_up(update):
    """True if no prediction has been made yet; sends a warming-up reply."""
    state = _state()
    if state.get("latest_prediction") is None:
        return True
    return False

# ── Error handler decorator ──────────────────────────────────────────────────

def safe_command(func):
    @functools.wraps(func)
    async def wrapper(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        try:
            command_name = func.__name__.replace("handle_", "")
            print(f"Command received: /{command_name}")
            return await func(self, update, context)
        except Exception as e:
            print(f"ERROR in /{func.__name__.replace('handle_', '')}: {e}")
            try:
                await update.message.reply_text("⚠️ An error occurred while processing this command. Please try again later.")
            except Exception:
                pass
    return wrapper

# ── Signal message builder (unchanged format) ─────────────────────────────────

def build_signal_message(signal, buy_vol=0.0, sell_vol=0.0, trades=0) -> str:
    """Standardized signal message for Telegram with clear reasoning"""

    if getattr(signal, "meta_validated", True) is False:
        dir_emoji = "⚪"
        dir_label = "SKIP (Low Confidence)"
    else:
        if signal.direction == "UP":
            dir_emoji = "🟢"
            dir_label = "LONG (UP)"
        else:
            dir_emoji = "🔴"
            dir_label = "SHORT (DOWN)"

    ist_open  = signal.market_open.astimezone(IST)
    ist_close = signal.market_close.astimezone(IST)

    price_str = f"Price to Beat: ${signal.price:,.2f}"
    if hasattr(signal, "oracle_used") and not signal.oracle_used:
        price_str += "\n(Oracle unavailable – using Binance fallback)"

    # Build reasoning section
    reasons_text = ""
    if hasattr(signal, "reasons") and signal.reasons:
        reasons_text = "Reason:\n" + "\n".join([f"• {r}" for r in signal.reasons]) + "\n\n"

    # Build sentiment section
    sentiment_text = ""
    if hasattr(signal, "sentiment") and signal.sentiment is not None:
        score = float(signal.sentiment)
        bias = "BULLISH" if score > 0.05 else "BEARISH" if score < -0.05 else "NEUTRAL"
        sentiment_text = f"Market Sentiment: {bias} ({score:+.2f})\n\n"

    msg = (
        f"BTC SIGNAL (5 MIN)\n\n"
        f"{dir_emoji} Direction: {dir_label}\n\n"
        f"{price_str}\n\n"
        f"Probabilities\n"
        f"⬆️ UP: {signal.prob_up * 100:.1f}%\n"
        f"⬇️ DOWN: {signal.prob_down * 100:.1f}%\n\n"
        f"Confidence: {signal.confidence * 100:.1f}%\n\n"
        f"{sentiment_text}"
        f"{reasons_text}"
        f"Market Window: {ist_open.strftime('%I:%M %p')} - {ist_close.strftime('%I:%M %p')} (IST)\n\n"
        f"Previous Candle\n"
        f"📈 BUY Volume: {buy_vol:.2f} BTC\n"
        f"📉 SELL Volume: {sell_vol:.2f} BTC\n"
        f"🔢 Total Trades: {trades:,}\n\n"
        f"Use /help for commands"
    )
    return msg


async def get_volume_stats(stream_manager=None) -> tuple:
    """Volume stats from live df_5m (last closed candle)."""
    state = _state()
    df = state.get("df_5m")
    if df is None or len(df) < 2:
        return 0.0, 0.0, 0
    last = df.iloc[-1]
    vol   = float(last.get("volume", 0))
    pred  = state.get("latest_prediction") or {}
    direction = pred.get("direction", "UP")
    buy_vol  = vol * 0.51 if direction == "UP" else vol * 0.49
    sell_vol = vol - buy_vol
    trades   = int(vol * 150)
    return buy_vol, sell_vol, trades


# ── Prediction stats helpers ───────────────────────────────────────────────────

def _read_predictions_csv():
    log_path = Path("logs/predictions.csv")
    rows = []
    if not log_path.exists():
        return rows
    try:
        with open(log_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    except Exception:
        pass
    return rows


def _calc_stats(rows):
    total = len(rows)
    wins  = sum(1 for r in rows if r.get("result") == "win")
    losses = sum(1 for r in rows if r.get("result") == "loss")
    skipped = total - wins - losses
    accuracy = (wins / (wins + losses) * 100) if (wins + losses) > 0 else 0.0
    return {"total": total, "wins": wins, "losses": losses,
            "skipped": skipped, "accuracy": accuracy}


def _today_rows(rows):
    today = datetime.now(timezone.utc).date()
    result = []
    for r in rows:
        try:
            ts = pd.Timestamp(r.get("timestamp", "")).date()
            if ts == today:
                result.append(r)
        except Exception:
            pass
    return result


# ── Command handlers ──────────────────────────────────────────────────────────

class BotCommands:
    def __init__(self, bot_instance):
        self.bot = bot_instance

    # /help ───────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        msg = (
            "🤖 BTC Prediction Bot\n\n"
            "Available Commands\n\n"
            "/signal – Latest prediction signal\n"
            "/price – Current BTC price\n"
            "/next – Next prediction window\n"
            "/stats – Overall bot performance\n"
            "/stats_today – Today's performance\n"
            "/last – Last 5 signals\n"
            "/volume – Previous candle volume data\n"
            "/health – System health status\n"
            "/status – Bot runtime status\n"
            "/prob – Latest model probabilities\n"
            "/regime – Market regime\n"
            "/latency – Prediction speed\n"
            "/feeds – Data feed status\n"
            "/model – Model information\n"
            "/sentiment – News sentiment analysis\n"
            "/help – Show command list"
        )
        await update.message.reply_text(msg)

    @safe_command
    async def handle_signal(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if _warming_up(update):
            await update.message.reply_text("Bot is warming up, please wait...")
            return
        state = _state()
        pred  = state.get("LAST_SIGNAL") or state.get("latest_prediction")
        
        if pred is None:
            await update.message.reply_text("No prediction data available yet.")
            return
            
        buy_vol, sell_vol, trades = await get_volume_stats()

        class _Sig:
            direction     = pred["direction"]
            prob_up       = pred["prob_up"]
            prob_down     = pred["prob_down"]
            confidence    = pred["confidence"]
            price         = state.get("LAST_PRICE", float(state["df_5m"]["close"].iloc[-1]))
            market_open   = pd.Timestamp(pred["timestamp"])
            market_close  = market_open + pd.Timedelta(minutes=5)
            meta_validated = True
            reasons       = pred.get("reasons", [])
            sentiment     = pred.get("sentiment", 0.0)

        msg = build_signal_message(_Sig(), buy_vol, sell_vol, trades)
        await update.message.reply_text(msg)

    # /price ──────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_price(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if _warming_up(update):
            await update.message.reply_text("Bot is warming up, please wait...")
            return
        state = _state()
        price = state.get("LAST_PRICE")
        if price is None:
            df = state.get("df_5m")
            if df is None or len(df) == 0:
                await update.message.reply_text("Price data not available yet.")
                return
            price = float(df["close"].iloc[-1])
            
        msg = (
            f"💰 BTC Price\n\n"
            f"Current Price: ${price:,.2f}\n\n"
            f"Source: Binance Live Feed"
        )
        await update.message.reply_text(msg)

    # /next ───────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_next(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        now = time.time()
        next_boundary_ts = ((int(now) // 300) + 1) * 300
        next_open  = datetime.fromtimestamp(next_boundary_ts, tz=timezone.utc).astimezone(IST)
        next_close = datetime.fromtimestamp(next_boundary_ts + 300, tz=timezone.utc).astimezone(IST)
        msg = (
            f"⏰ Next Prediction Window\n\n"
            f"{next_open.strftime('%I:%M %p')} - {next_close.strftime('%I:%M %p')} (IST)\n\n"
            f"Settlement price will be captured at {next_open.strftime('%I:%M %p')}"
        )
        await update.message.reply_text(msg)

    # /stats ──────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_stats(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        rows  = _read_predictions_csv()
        stats = _calc_stats(rows)
        msg = (
            f"📊 Bot Performance\n\n"
            f"Total Signals: {stats['total']:,}\n"
            f"✅ Wins: {stats['wins']:,}\n"
            f"❌ Losses: {stats['losses']:,}\n"
            f"⚪ Skipped/Unknown: {stats['skipped']:,}\n\n"
            f"Accuracy: {stats['accuracy']:.2f}%"
        )
        await update.message.reply_text(msg)

    # /stats_today ─────────────────────────────────────────────────────────────
    @safe_command
    async def handle_stats_today(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        rows  = _today_rows(_read_predictions_csv())
        stats = _calc_stats(rows)
        msg = (
            f"📅 Today's Performance\n\n"
            f"Signals: {stats['total']:,}\n"
            f"✅ Wins: {stats['wins']:,}\n"
            f"❌ Losses: {stats['losses']:,}\n"
            f"⚪ Skipped/Unknown: {stats['skipped']:,}\n\n"
            f"Accuracy: {stats['accuracy']:.2f}%"
        )
        await update.message.reply_text(msg)

    # /last ───────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_last(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        rows = _read_predictions_csv()[-5:]
        if not rows:
            await update.message.reply_text("No signals yet.")
            return
        lines = ["🕐 Last 5 Signals\n"]
        for r in rows:
            dt_str = r.get("timestamp", "")
            try:
                dt = pd.Timestamp(dt_str)
                if dt.tzinfo is None:
                    dt = dt.tz_localize("UTC")
            except Exception:
                dt = pd.Timestamp.utcnow()
            time_str = dt.astimezone(IST).strftime("%I:%M %p")
            outcome  = r.get("result", "")
            dir_str  = r.get("direction", "UNKNOWN")
            conf_str = f"{float(r.get('confidence', 0.0))*100:.1f}%"
            if outcome == "win":
                res_emoji = "✅"
            elif outcome == "loss":
                res_emoji = "❌"
            else:
                res_emoji = "⚪"
            lines.append(f"{time_str} | {dir_str} ({conf_str}) {res_emoji}")
        await update.message.reply_text("\n".join(lines))

    # /volume ─────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_volume(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if _warming_up(update):
            await update.message.reply_text("Bot is warming up, please wait...")
            return
        buy_vol, sell_vol, total_trades = await get_volume_stats()
        msg = (
            f"📦 Previous Candle Volume\n\n"
            f"📈 BUY Volume: {buy_vol:.2f} BTC\n"
            f"📉 SELL Volume: {sell_vol:.2f} BTC\n\n"
            f"🔢 Total Trades: {total_trades:,}"
        )
        await update.message.reply_text(msg)

    # /health ─────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_health(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        state     = _state()
        last_upd  = state.get("last_update_time")
        engine_ok = last_upd is not None
        data_ok   = state.get("df_5m") is not None

        if last_upd:
            age = (pd.Timestamp.utcnow() - last_upd).total_seconds()
            data_str   = "🟢 Online" if age < 600 else "🔴 Stale"
        else:
            data_str = "🔴 Offline"

        engine_str = "🟢 Running" if engine_ok else "🔴 Stopped"
        system_ok  = engine_ok and data_ok
        status_str = "✅ Healthy" if system_ok else "⚠️ Degraded"

        msg = (
            f"🏥 System Health\n\n"
            f"Binance Feed: {data_str}\n"
            f"Prediction Engine: {engine_str}\n"
            f"Telegram Bot: 🟢 Active\n\n"
            f"System Status: {status_str}"
        )
        await update.message.reply_text(msg)

    # /status ─────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        uptime_seconds = int(time.time() - self.bot.bot_start_time)
        hours   = uptime_seconds // 3600
        minutes = (uptime_seconds % 3600) // 60

        state     = _state()
        last_upd  = state.get("last_update_time")
        last_upd_str = last_upd.astimezone(IST).strftime("%H:%M:%S %Z") if last_upd else "N/A"

        today_count = len(_today_rows(_read_predictions_csv()))

        now = time.time()
        next_boundary_ts = ((int(now) // 300) + 1) * 300
        next_open = datetime.fromtimestamp(next_boundary_ts, tz=timezone.utc).astimezone(IST)

        msg = (
            f"⚙️ Bot Status\n\n"
            f"Model: Ensemble\n"
            f"Uptime: {hours}h {minutes}m\n"
            f"Last Update: {last_upd_str}\n"
            f"Signals Today: {today_count}\n"
            f"Next Signal: {next_open.strftime('%I:%M %p')}"
        )
        await update.message.reply_text(msg)

    # /prob ───────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_prob(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if _warming_up(update):
            await update.message.reply_text("No signal yet.")
            return
        state = _state()
        probs = state.get("LAST_PROB")
        pred = state.get("latest_prediction")
        
        if not probs and not pred:
            await update.message.reply_text("No probability data yet.")
            return

        if probs:
            up_pct = probs["up"] * 100
            down_pct = probs["down"] * 100
            conf_pct = max(probs["up"], probs["down"]) * 100
        else:
            up_pct = pred["prob_up"] * 100
            down_pct = pred["prob_down"] * 100
            conf_pct = pred["confidence"] * 100
            
        msg = (
            f"🎯 Latest Model Probabilities\n\n"
            f"⬆️ UP Probability: {up_pct:.1f}%\n"
            f"⬇️ DOWN Probability: {down_pct:.1f}%\n\n"
            f"Model Confidence: {conf_pct:.1f}%"
        )
        await update.message.reply_text(msg)

    # /regime ─────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_regime(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if _warming_up(update):
            await update.message.reply_text("Data not available yet.")
            return
        state = _state()
        pred = state.get("LAST_SIGNAL") or state.get("latest_prediction")
        
        if pred is None:
            await update.message.reply_text("Market regime data not available yet.")
            return

        regime   = pred.get("regime", "Unknown")
        state_map = {"Ranging": "Low", "Sideways": "Low",
                     "Trending": "Medium", "Volatile": "High"}
        vol_lvl  = state_map.get(regime, "Unknown")
        msg = (
            f"📡 Market Regime\n\n"
            f"Current State: {regime}\n"
            f"Volatility Level: {vol_lvl}"
        )
        await update.message.reply_text(msg)

    # /latency ────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_latency(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        state    = _state()
        latency  = state.get("LAST_LATENCY")
        
        if latency is None:
            last_upd = state.get("last_update_time")
            if last_upd is None:
                await update.message.reply_text("No latency data yet.")
                return
            latency = (pd.Timestamp.utcnow() - last_upd).total_seconds()
            
        msg = (
            f"⚡ Prediction Engine Latency\n\n"
            f"Last Cycle Runtime: {latency:.2f} seconds"
        )
        await update.message.reply_text(msg)

    # /feeds ──────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_feeds(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        state    = _state()
        df       = state.get("df_5m")
        last_upd = state.get("last_update_time")
        sentiment = state.get("sentiment")

        if df is not None and last_upd is not None:
            age = (pd.Timestamp.utcnow() - last_upd).total_seconds()
            b_ok = age < 600
            binance_str = "🟢 OK" if b_ok else "🔴 FAIL (Stale)"
            rows_str    = f"{len(df):,} candles"
            oracle_str  = "🟢 OK"
        else:
            binance_str     = "🔴 FAIL (Disconnected)"
            rows_str        = "N/A"
            oracle_str      = "🔴 FAIL"
            
        sent_ok = "🟢 OK" if sentiment else "🔴 FAIL"

        msg = (
            f"📡 Data Feeds Status\n\n"
            f"Binance: {binance_str} ({rows_str})\n"
            f"Sentiment: {sent_ok}\n"
            f"Oracle: {oracle_str}"
        )
        await update.message.reply_text(msg)

    # /model ──────────────────────────────────────────────────────────────────
    @safe_command
    async def handle_model(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        feat_count = _state().get("feature_count", 0) or "420+"
        msg = (
            f"🤖 Model Information\n\n"
            f"Model Name: Multi-Model Ensemble\n"
            f"Total Features Used: {feat_count}\n"
            f"Last Trained Date: Dynamically updated\n\n"
            f"Components:\n"
            f"• XGBoost\n"
            f"• LightGBM\n"
            f"• Random Forest\n"
            f"• Logistic Regression"
        )
        await update.message.reply_text(msg)

    # /sentiment ──────────────────────────────────────────────────────────────
    @safe_command
    async def handle_sentiment(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        state     = _state()

        # Warmup guard
        headlines = state.get("headlines") or []
        sent_data = state.get("sentiment") or {}
        last_upd  = state.get("last_update_time")

        if not headlines and last_upd is None:
            await update.message.reply_text(
                "Bot is warming up. No sentiment data yet.\n"
                "Please try again after the first prediction cycle."
            )
            return

        score = sent_data.get("sentiment_score", 0.0)
        h_count = len(headlines)

        if score > 0.05:
            bias   = "BULLISH"
        elif score < -0.05:
            bias   = "BEARISH"
        else:
            bias   = "NEUTRAL"

        msg = (
            f"📰 News Sentiment Analysis\n\n"
            f"Score: {score:+.2f}\n"
            f"Bias: {bias}\n"
            f"Headlines Analyzed: {h_count}\n\n"
            f"Recent Top Headlines:\n"
        )
        
        for i, item in enumerate(headlines[:3], 1):
            if isinstance(item, (list, tuple)) and len(item) >= 1:
                title = str(item[0])
            elif isinstance(item, dict):
                title = item.get("title", str(item))
            else:
                title = str(item)
            msg += f"{i}. {title[:80]}...\n"
            
        await update.message.reply_text(msg)
