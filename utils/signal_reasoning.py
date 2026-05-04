import pandas as pd

def generate_signal_reasons(prediction: dict, df_5m: pd.DataFrame, sentiment_data: dict) -> list:
    """
    Generate clear reasoning for a BTC prediction signal.
    
    Rules:
    - Momentum: 
        If last candle was a drop and prediction is UP -> "possible reversal"
        If last candle was a rise and prediction is DOWN -> "possible pullback"
    - Confidence:
        > 0.8 -> "strong model conviction"
        < 0.55 -> "weak model signal"
    - Sentiment:
        Bullish, Bearish, or Neutral based on news sentiment score.
    """
    reasons = []
    
    direction = prediction.get("direction", "UP")
    confidence = prediction.get("confidence", 0.0)
    
    # 1. Momentum
    if df_5m is not None and not df_5m.empty:
        last_candle = df_5m.iloc[-1]
        prev_open = float(last_candle.get('open', 0))
        prev_close = float(last_candle.get('close', 0))
        
        if prev_close < prev_open and direction == "UP":
            reasons.append("Momentum: possible reversal (drop + UP)")
        elif prev_close > prev_open and direction == "DOWN":
            reasons.append("Momentum: possible pullback (rise + DOWN)")
            
    # 2. Confidence
    if confidence > 0.8:
        reasons.append("Confidence: strong model conviction")
    elif confidence < 0.55:
        reasons.append("Confidence: weak model signal")
        
    # 3. Sentiment
    if sentiment_data:
        score = sentiment_data.get("sentiment_score", 0.0)
        if score > 0.05:
            reasons.append("Sentiment: bullish market news")
        elif score < -0.05:
            reasons.append("Sentiment: bearish market news")
        else:
            reasons.append("Sentiment: neutral market bias")
            
    return reasons[:4]
