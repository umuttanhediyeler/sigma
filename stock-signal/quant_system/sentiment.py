"""
sentiment.py — News Sentiment Analysis Module.
Engines: VADER (fast) | TextBlob (simple) | FinBERT (accurate, financial NLP).
All return score in [-1.0, +1.0].
"""

import re
from typing import List, Union
import os
import yaml
from logger import setup_logger

logger = setup_logger(__name__)


def load_sentiment_config(path="config.yaml"):
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(__file__), path)
    with open(path) as f: return yaml.safe_load(f).get("sentiment", {})


class BaseSentimentEngine:
    def score(self, text: str) -> float: raise NotImplementedError
    def score_batch(self, texts): return [self.score(t) for t in texts]


class VADERSentimentEngine(BaseSentimentEngine):
    """VADER — rule-based, fast, ideal for news. No model download needed."""
    def __init__(self):
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self.analyzer = SentimentIntensityAnalyzer()
            logger.info("VADER engine loaded.")
        except ImportError:
            raise ImportError("Run: pip install vaderSentiment")
    def score(self, text): return self.analyzer.polarity_scores(text)["compound"]


class TextBlobSentimentEngine(BaseSentimentEngine):
    """TextBlob — simple polarity in [-1, +1]."""
    def __init__(self):
        try:
            from textblob import TextBlob
            self._TB = TextBlob
            logger.info("TextBlob engine loaded.")
        except ImportError:
            raise ImportError("Run: pip install textblob")
    def score(self, text): return self._TB(text).sentiment.polarity


class FinBERTSentimentEngine(BaseSentimentEngine):
    """FinBERT — BERT fine-tuned on financial text. Most accurate. Needs transformers+torch."""
    def __init__(self):
        try:
            from transformers import pipeline
            self._pipeline = pipeline("text-classification", model="ProsusAI/finbert", return_all_scores=True)
            logger.info("FinBERT engine loaded.")
        except ImportError:
            raise ImportError("Run: pip install transformers torch")
    def score(self, text):
        label_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
        results = self._pipeline(text[:512])[0]
        return sum(label_map[r["label"]] * r["score"] for r in results if r["label"] in label_map)


class SentimentAnalyzer:
    """Unified interface. Engine selected via config.yaml → sentiment.engine."""

    def __init__(self, config_path="config.yaml"):
        cfg = load_sentiment_config(config_path)
        name = cfg.get("engine", "vader").lower()
        self.pos_thresh = cfg.get("positive_threshold", 0.05)
        self.neg_thresh = cfg.get("negative_threshold", -0.05)
        engines = {"vader": VADERSentimentEngine, "textblob": TextBlobSentimentEngine, "finbert": FinBERTSentimentEngine}
        if name not in engines: raise ValueError(f"Unknown engine: '{name}'")
        self.engine = engines[name]()
        logger.info(f"SentimentAnalyzer using: {name}")

    def analyze(self, headlines: Union[str, List[str]]) -> dict:
        """
        Analyze headlines. Returns:
            {"score": float[-1,+1], "label": str, "individual_scores": list, "count": int}
        """
        if isinstance(headlines, str): headlines = [headlines]
        headlines = [re.sub(r"\s+", " ", h).strip() for h in headlines if h.strip()]
        if not headlines:
            return {"score": 0.0, "label": "neutral", "individual_scores": [], "count": 0}
        scores = self.engine.score_batch(headlines)
        mean = sum(scores) / len(scores)
        label = "positive" if mean >= self.pos_thresh else ("negative" if mean <= self.neg_thresh else "neutral")
        result = {"score": round(mean, 4), "label": label, "individual_scores": [round(s, 4) for s in scores], "count": len(headlines)}
        logger.info(f"Sentiment: {label} | score={mean:.4f} | count={len(headlines)}")
        return result
