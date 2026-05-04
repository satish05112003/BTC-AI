"""
News & Sentiment Analysis Module
==================================
Fetches crypto news from free sources and performs sentiment analysis.

Sources:
  - RSS feeds (CoinDesk, CoinTelegraph, Bitcoin Magazine)
  - CryptoPanic free tier (optional, requires API key)

Sentiment Analysis:
  - VADER (primary, always available)
  - FinBERT (optional, if transformers is installed)

Outputs:
  - sentiment_score: float (-1.0 to +1.0)
  - news_volume: int (number of relevant headlines)
"""
import logging
import time
import re
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── RSS Feed URLs ─────────────────────────────────────────────────────────────
RSS_FEEDS = [
    "https://cryptopanic.com/news/rss/",
    "https://cointelegraph.com/rss",
    "https://news.google.com/rss/search?q=bitcoin",
]

# ── Keywords for BTC filtering ────────────────────────────────────────────────
BTC_KEYWORDS = [
    "bitcoin", "btc", "crypto", "cryptocurrency",
    "satoshi", "halving", "mining", "blockchain",
]


# ── RSS Feed Parser ───────────────────────────────────────────────────────────

def fetch_rss_headlines(max_age_hours: int = 4) -> List[Dict]:
    """
    Fetch headlines from RSS feeds.
    Returns list of dicts with 'title', 'published', 'source'.
    """
    try:
        import feedparser
    except ImportError:
        logger.warning("feedparser not installed. Run: pip install feedparser")
        return []

    cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
    headlines = []

    for feed_url in RSS_FEEDS:
        try:
            feed = feedparser.parse(feed_url)
            source = feed.feed.get("title", feed_url)[:30]

            for entry in feed.entries[:20]:  # Latest 20 per feed
                title = entry.get("title", "").strip()
                if not title:
                    continue

                # Parse publication date
                pub_date = None
                for date_field in ["published_parsed", "updated_parsed"]:
                    parsed = entry.get(date_field)
                    if parsed:
                        try:
                            pub_date = datetime(*parsed[:6], tzinfo=timezone.utc)
                        except Exception:
                            pass
                        break

                if pub_date is None:
                    pub_date = datetime.now(timezone.utc)

                # Filter by recency
                if pub_date < cutoff:
                    continue

                # Filter by BTC relevance
                title_lower = title.lower()
                if any(kw in title_lower for kw in BTC_KEYWORDS):
                    headlines.append({
                        "title": title,
                        "published": pub_date,
                        "source": source,
                    })

        except Exception as e:
            logger.debug(f"RSS fetch failed for {feed_url}: {e}")
            continue

    logger.info(f"Fetched {len(headlines)} BTC-relevant headlines from RSS feeds")
    return headlines


# ── CryptoPanic (optional) ────────────────────────────────────────────────────

def fetch_cryptopanic(api_key: str = None, max_results: int = 20) -> List[Dict]:
    """
    Fetch headlines from CryptoPanic free tier.
    Requires API key (optional - set CRYPTOPANIC_API_KEY env var).
    """
    if not api_key:
        import os
        api_key = os.environ.get("CRYPTOPANIC_API_KEY", "")

    if not api_key:
        return []

    try:
        import requests
        url = "https://cryptopanic.com/api/v1/posts/"
        params = {
            "auth_token": api_key,
            "currencies": "BTC",
            "kind": "news",
            "public": "true",
        }
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        headlines = []
        for item in data.get("results", [])[:max_results]:
            headlines.append({
                "title": item.get("title", ""),
                "published": datetime.fromisoformat(
                    item["published_at"].replace("Z", "+00:00")
                ) if "published_at" in item else datetime.now(timezone.utc),
                "source": "CryptoPanic",
            })
        logger.info(f"Fetched {len(headlines)} headlines from CryptoPanic")
        return headlines
    except Exception as e:
        logger.debug(f"CryptoPanic fetch failed: {e}")
        return []


# ── VADER Sentiment ───────────────────────────────────────────────────────────

_vader_analyzer = None

def _get_vader():
    """Lazy-load VADER sentiment analyzer."""
    global _vader_analyzer
    if _vader_analyzer is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _vader_analyzer = SentimentIntensityAnalyzer()
            logger.info("VADER sentiment analyzer loaded")
        except ImportError:
            logger.warning("vaderSentiment not installed. Run: pip install vaderSentiment")
            return None
    return _vader_analyzer


def vader_sentiment(text: str) -> float:
    """
    Compute VADER compound sentiment score for text.
    Returns float in [-1.0, +1.0].
    """
    analyzer = _get_vader()
    if analyzer is None:
        return 0.0
    scores = analyzer.polarity_scores(text)
    return scores["compound"]


# ── FinBERT Sentiment (Optional) ──────────────────────────────────────────────

_finbert_pipeline = None
_finbert_available = None

def _get_finbert():
    """Lazy-load FinBERT pipeline. Returns None if not available."""
    global _finbert_pipeline, _finbert_available
    if _finbert_available is False:
        return None
    if _finbert_pipeline is not None:
        return _finbert_pipeline

    try:
        from transformers import pipeline
        _finbert_pipeline = pipeline(
            "sentiment-analysis",
            model="ProsusAI/finbert",
            device=-1,  # CPU
            truncation=True,
            max_length=512,
        )
        _finbert_available = True
        logger.info("FinBERT sentiment pipeline loaded")
        return _finbert_pipeline
    except Exception as e:
        logger.info(f"FinBERT not available (using VADER only): {e}")
        _finbert_available = False
        return None


def finbert_sentiment(text: str) -> float:
    """
    Compute FinBERT sentiment score.
    Returns float in [-1.0, +1.0].
    """
    pipe = _get_finbert()
    if pipe is None:
        return 0.0
    try:
        result = pipe(text[:512])[0]
        label = result["label"].lower()
        score = result["score"]
        if label == "positive":
            return score
        elif label == "negative":
            return -score
        else:
            return 0.0
    except Exception:
        return 0.0


# ── Combined Sentiment Analysis ──────────────────────────────────────────────

def analyze_headlines(headlines: List[Dict],
                      use_finbert: bool = False) -> Dict:
    """
    Analyze a list of headlines and return aggregated sentiment.

    Returns:
        {
            'sentiment_score': float (-1 to +1),
            'news_volume': int,
            'headline_scores': list of (title, score),
            'bullish_count': int,
            'bearish_count': int,
            'neutral_count': int,
        }
    """
    if not headlines:
        return {
            "sentiment_score": 0.0,
            "news_volume": 0,
            "headline_scores": [],
            "bullish_count": 0,
            "bearish_count": 0,
            "neutral_count": 0,
        }

    scores = []
    headline_scores = []

    for h in headlines:
        title = h["title"]

        # VADER score
        v_score = vader_sentiment(title)

        # Optional FinBERT score
        if use_finbert:
            f_score = finbert_sentiment(title)
            # Weighted average: 40% VADER, 60% FinBERT
            combined = 0.4 * v_score + 0.6 * f_score
        else:
            combined = v_score

        scores.append(combined)
        headline_scores.append((title, combined))

    scores = np.array(scores)

    # Recency-weighted average (more recent = higher weight)
    if len(headlines) > 1:
        now = datetime.now(timezone.utc)
        ages = np.array([
            max(1, (now - h["published"]).total_seconds() / 3600)
            for h in headlines
        ])
        weights = 1.0 / ages  # inverse age weighting
        weights /= weights.sum()
        sentiment_score = float(np.dot(scores, weights))
    else:
        sentiment_score = float(scores[0]) if len(scores) > 0 else 0.0

    # Clamp to [-1, 1]
    sentiment_score = max(-1.0, min(1.0, sentiment_score))

    bullish = int((scores > 0.1).sum())
    bearish = int((scores < -0.1).sum())
    neutral = int(len(scores) - bullish - bearish)

    return {
        "sentiment_score": sentiment_score,
        "news_volume": len(headlines),
        "headline_scores": headline_scores,
        "bullish_count": bullish,
        "bearish_count": bearish,
        "neutral_count": neutral,
    }


# ── Public API ────────────────────────────────────────────────────────────────

def get_current_sentiment(max_age_hours: int = 24,
                          use_finbert: bool = False) -> Dict:
    """
    Main function: fetch latest news and compute sentiment.
    Returns dict with sentiment_score and news_volume.
    """
    fallback = {
        "sentiment_score": 0.0,
        "news_volume": 0,
        "bullish_count": 0,
        "bearish_count": 0,
        "neutral_count": 0,
        "headline_scores": [],
    }
    
    try:
        headlines = fetch_rss_headlines(max_age_hours=max_age_hours)
        if not headlines:
            print("Sentiment: +0.00 | News: 0")
            return fallback
            
        result = analyze_headlines(headlines, use_finbert=use_finbert)
        
        # Ensure we always have valid defaults
        score = result.get("sentiment_score", 0.0)
        volume = result.get("news_volume", 0)
        
        # Log exactly as requested
        print(f"Sentiment: {score:+.2f} | News: {volume}")
        
        return result
    except Exception as e:
        logger.error(f"Sentiment engine failure: {e}")
        print("Sentiment: +0.00 | News: 0")
        return fallback


def create_sentiment_features(sentiment_data: Dict) -> pd.Series:
    """
    Convert sentiment analysis result into features for the model.
    Returns a Series with named features.
    """
    return pd.Series({
        "sentiment_score": sentiment_data.get("sentiment_score", 0.0),
        "news_volume": sentiment_data.get("news_volume", 0),
        "bullish_ratio": (
            sentiment_data.get("bullish_count", 0) /
            max(sentiment_data.get("news_volume", 1), 1)
        ),
        "bearish_ratio": (
            sentiment_data.get("bearish_count", 0) /
            max(sentiment_data.get("news_volume", 1), 1)
        ),
        "sentiment_abs": abs(sentiment_data.get("sentiment_score", 0.0)),
        "has_news": int(sentiment_data.get("news_volume", 0) > 0),
    })


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    result = get_current_sentiment()
    print(f"\nSentiment Score: {result['sentiment_score']:+.3f}")
    print(f"News Volume: {result['news_volume']}")
    for title, score in result.get("headline_scores", [])[:10]:
        print(f"  [{score:+.2f}] {title[:80]}")
