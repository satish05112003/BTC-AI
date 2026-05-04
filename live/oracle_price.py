import logging
import time
import requests
import pandas as pd

logger = logging.getLogger(__name__)

RPC_ENDPOINTS = [
    "https://polygon-rpc.com",
    "https://rpc-mainnet.maticvigil.com",
    "https://1rpc.io/matic"
]

def _rpc_call(data_str: str, timeout: float = 1.0):
    """Helper to call RPC and return decoded tuple: (roundId, price, updatedAt)"""
    payload = {
        "jsonrpc": "2.0",
        "method": "eth_call",
        "params": [{
            "to": "0xc907E116054Ad103354f2D350FD2455D0EB91572",
            "data": data_str
        }, "latest"],
        "id": 1
    }
    
    # Retry up to 3 times
    for attempt in range(1, 4):
        for rpc_url in RPC_ENDPOINTS:
            try:
                resp = requests.post(rpc_url, json=payload, timeout=timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    if "result" in data and data["result"] != "0x":
                        hex_str = data["result"][2:]  # Strip '0x'
                        if len(hex_str) >= 320:  # 5 words * 64 hex chars
                            roundId = int(hex_str[0:64], 16)
                            answer_hex = hex_str[64:128]
                            answer = int(answer_hex, 16)
                            if answer >= 2**255:  # Handle negative values for int256
                                answer -= 2**256
                            
                            updatedAt = int(hex_str[192:256], 16)
                            price = answer / 1e8
                            
                            if price > 0:
                                return roundId, price, updatedAt
            except Exception:
                pass
    return None, None, None

def fetch_chainlink_price_rpc(candle_close_ts: int = None, timeout: float = 1.0) -> float:
    # Step 1: Fetch latestRoundData
    latest_roundId, latest_price, latest_updatedAt = _rpc_call("0xfeaf968c", timeout)
    
    if latest_roundId is None:
        logger.warning("Oracle fetch failed completely (latestRoundData).")
        return None

    if not candle_close_ts:
        return latest_price

    candidates = []

    if latest_updatedAt <= candle_close_ts:
        candidates.append((latest_roundId, latest_price, latest_updatedAt))

    # Step 2: Loop backwards max 5 rounds
    for i in range(1, 6):
        target_round = latest_roundId - i
        round_hex = hex(target_round)[2:].zfill(64)
        data_str = "0x9a6fc8f5" + round_hex  # getRoundData(uint80)
        
        r_id, r_price, r_updatedAt = _rpc_call(data_str, timeout)
        
        if r_id and r_updatedAt <= candle_close_ts:
            candidates.append((r_id, r_price, r_updatedAt))

    logger.info(f"candle_close_time: {candle_close_ts}")
    if candidates:
        logger.info(f"Candidate rounds: {[(c[0], c[2]) for c in candidates]}")
        # Step 3: Select round with MAX(updatedAt)
        best_round = max(candidates, key=lambda x: x[2])
        
        # Calculate delay: now - (candle_time + 5 minutes)
        now = time.time()
        window_end = candle_close_ts + 300  # 5 minutes = 300 seconds
        delay = now - window_end
        if delay < 0:
            delay = 0
        
        logger.info(f"selected roundId: {best_round[0]}, selected updatedAt: {best_round[2]}, delay: {delay:.1f}s")
        return best_round[1]

    # Fallback: No valid round found
    logger.warning("No exact oracle round found, using latest price")
    
    # Calculate delay: now - (candle_time + 5 minutes)
    now = time.time()
    window_end = candle_close_ts + 300  # 5 minutes = 300 seconds
    delay = now - window_end
    if delay < 0:
        delay = 0
    
    logger.info(f"selected roundId: {latest_roundId}, selected updatedAt: {latest_updatedAt}, delay: {delay:.1f}s")
    return latest_price

def get_current_oracle_price(fallback_price: float = None, candle_close_ts: int = None) -> tuple:
    """
    Fetches the current oracle price aligned with candle close time.
    Returns (price, oracle_used)
    """
    price = fetch_chainlink_price_rpc(candle_close_ts=candle_close_ts, timeout=1.0)
    if price is not None and price > 0:
        return price, True
    else:
        logger.warning("Oracle failed after retries → using Binance fallback")
        if fallback_price is not None:
            return fallback_price, False
        else:
            return None, False