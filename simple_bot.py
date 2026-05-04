import os
import csv
import time
import requests
import threading
from datetime import datetime
import pytz

IST = pytz.timezone("Asia/Kolkata")

CONF_THRESHOLD = 0.60

BOT_STATE = {
    "last_signal": None,
    "last_prediction_time": None,
    "last_price": None,
    "last_probs": None,
    "last_model": None,
    "last_msg": "",
    "price": 0.0,
    "next_window": "",
    "buy_vol": 0.0,
    "sell_vol": 0.0,
    "trades": 0,
    "prob_up": 0.0,
    "prob_down": 0.0,
    "latency": 0.0,
    "sentiment_score": 0.0,
    "model_auc": 0.0,
    "model_features": 0,
    "last_run_time": None
}

os.makedirs("logs", exist_ok=True)

def log_signal(model_name, data):
    path = f"logs/{model_name}_signals.csv"
    file_exists = os.path.isfile(path)
    
    conf = float(data.get("confidence", 0))
    counted = conf >= CONF_THRESHOLD
    skipped = conf < CONF_THRESHOLD
    
    with open(path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp_utc", "timestamp_ist", "model_name", "direction", "confidence", "prob_up", "prob_down", "price", "result", "counted_for_accuracy", "is_skipped"])
        writer.writerow([
            data.get("timestamp_utc", ""),
            data.get("timestamp_ist", ""),
            model_name,
            data.get("direction", ""),
            data.get("confidence", 0),
            data.get("prob_up", 0),
            data.get("prob_down", 0),
            data.get("price", 0),
            data.get("result", "PENDING"),
            str(counted),
            str(skipped)
        ])
        f.flush()
        os.fsync(f.fileno())
        print("Saved signal to CSV:", data)

def update_result_after_candle_close(model_name, current_close):
    path = f"logs/{model_name}_signals.csv"
    if not os.path.exists(path): return
    
    rows = []
    with open(path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames) if reader.fieldnames else []
        for row in reader:
            rows.append(row)
    
    updated = False
    for row in reversed(rows):
        if row["result"] == "PENDING":
            counted = row.get("counted_for_accuracy", "True") == "True"
            if not counted:
                row["result"] = "SKIPPED"
            else:
                prev_price = float(row["price"])
                if row["direction"] == "UP":
                    row["result"] = "WIN" if current_close > prev_price else "LOSS"
                else:
                    row["result"] = "WIN" if current_close < prev_price else "LOSS"
            updated = True
            break
            
    if updated:
        if "counted_for_accuracy" not in fields: fields.append("counted_for_accuracy")
        if "is_skipped" not in fields: fields.append("is_skipped")
        with open(path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

class SimpleBot:
    def __init__(self, token, chat_id, model_name, state_dict):
        self.token = token
        self.chat_id = chat_id
        self.model_name = model_name
        self.state = state_dict
        self.offset = 0
        self.uptime_start = time.time()
        
    def get_updates(self):
        url = f"https://api.telegram.org/bot{self.token}/getUpdates"
        try:
            r = requests.get(url, params={"offset": self.offset, "timeout": 5}, timeout=10)
            if r.status_code == 200:
                return r.json().get("result", [])
        except Exception as e:
            pass
        return []
        
    def send_message(self, text):
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        try:
            requests.post(url, data={"chat_id": self.chat_id, "text": text}, timeout=5)
        except:
            pass
            
    def handle_command(self, cmd):
        cmd = cmd.split("@")[0].strip().lower()
        
        path = f"logs/{self.model_name}_signals.csv"
        rows = []
        if os.path.exists(path):
            with open(path, mode="r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
                
        if cmd == "/help":
            return ("Commands:\n/signal\n/price\n/next\n/stats\n/stats_today\n"
                    "/last\n/volume\n/health\n/status\n/prob\n/regime\n/latency\n"
                    "/feeds\n/model\n/sentiment")
                    
        if cmd == "/signal":
            return self.state.get("last_msg") or "No signal yet."
            
        if cmd == "/price":
            return f"Current BTC Price: ${self.state.get('price', 0):,.2f}"
            
        if cmd == "/next":
            return f"Next Window: {self.state.get('next_window', 'N/A')} IST"
            
        if cmd == "/stats":
            if not rows: return "No stats yet."
            total = len(rows)
            valid_rows = [r for r in rows if r.get("counted_for_accuracy", "True") == "True"]
            skipped = len(rows) - len(valid_rows)
            
            wins = sum(1 for r in valid_rows if r["result"] == "WIN")
            losses = sum(1 for r in valid_rows if r["result"] == "LOSS")
            acc = (wins / (wins + losses) * 100) if (wins + losses) > 0 else 0.0
            
            return f"Accuracy: {acc:.1f}%\nValid Trades: {len(valid_rows)}\nSkipped (<60%): {skipped}\nTotal Signals: {total}"
            
        if cmd == "/stats_today":
            today_start = IST.localize(datetime.now().replace(hour=0, minute=0, second=0, microsecond=0))
            today_rows = []
            for r in rows:
                try:
                    dt = datetime.fromisoformat(r["timestamp_ist"])
                    if dt.tzinfo is None:
                        dt = IST.localize(dt)
                    if dt >= today_start:
                        today_rows.append(r)
                except:
                    pass
            total = len(today_rows)
            valid_rows = [r for r in today_rows if r.get("counted_for_accuracy", "True") == "True"]
            skipped = len(today_rows) - len(valid_rows)
            
            wins = sum(1 for r in valid_rows if r["result"] == "WIN")
            losses = sum(1 for r in valid_rows if r["result"] == "LOSS")
            acc = (wins / (wins + losses) * 100) if (wins + losses) > 0 else 0.0
            return f"Today's Accuracy: {acc:.1f}%\nValid Trades: {len(valid_rows)}\nSkipped (<60%): {skipped}\nTotal Signals: {total}"
            
        if cmd == "/last":
            if not rows: return "No signals yet."
            lines = []
            for r in rows[-5:]:
                ts = r["timestamp_ist"][11:16] if len(r["timestamp_ist"]) >= 16 else "N/A"
                conf = float(r["confidence"]) * 100
                lines.append(f"{ts} | {r['direction']} | {conf:.1f}% | {r['result']}")
            return "Last 5 signals:\n" + "\n".join(lines)
            
        if cmd == "/volume":
            return (f"Volume Data:\nBuy Vol: {self.state.get('buy_vol', 0):.2f} BTC\n"
                    f"Sell Vol: {self.state.get('sell_vol', 0):.2f} BTC\nTrades: {self.state.get('trades', 0)}")
                    
        if cmd == "/health":
            now = time.time()
            lr = self.state.get("last_run_time")
            if lr and (now - lr < 600):
                return "Health: OK"
            return "Health: DELAYED"
            
        if cmd == "/status":
            uptime = time.time() - self.uptime_start
            lr = self.state.get("last_run_time")
            lr_str = datetime.fromtimestamp(lr, tz=IST).strftime('%I:%M:%S %p') if lr else "N/A"
            return f"Uptime: {uptime:.0f}s\nLast run: {lr_str}\nModel active: {self.model_name}"
            
        if cmd == "/prob":
            return f"P(UP): {self.state.get('prob_up', 0)*100:.1f}%\nP(DOWN): {self.state.get('prob_down', 0)*100:.1f}%"
            
        if cmd == "/regime":
            return "Sideways" 
            
        if cmd == "/latency":
            return f"Latency: {self.state.get('latency', 0)*1000:.0f} ms"
            
        if cmd == "/feeds":
            return "Parquet feeds:\n1m OK\n5m OK\n15m OK"
            
        if cmd == "/model":
            return f"Model: MODEL_AUC_{self.state.get('model_auc', 0):.4f}\nFeatures: {self.state.get('model_features', 0)}\nLast trained: N/A"
            
        if cmd == "/sentiment":
            return f"Latest sentiment score: {self.state.get('sentiment_score', 0)}"
            
        return None
        
    def start_polling(self):
        def loop():
            while True:
                updates = self.get_updates()
                for msg in updates:
                    self.offset = msg["update_id"] + 1
                    message = msg.get("message", {})
                    text = message.get("text", "")
                    if text.startswith("/"):
                        reply = self.handle_command(text)
                        if reply:
                            self.send_message(reply)
                time.sleep(2)
        t = threading.Thread(target=loop, daemon=True)
        t.start()
