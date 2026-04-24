"""
strategy.py — Signal Engine.
Weighted multi-factor scoring: RSI + MACD + MA Cross + Bollinger + Sentiment → BUY/SELL/HOLD.
All weights and thresholds configurable via config.yaml.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Optional
import os
import yaml
from logger import setup_logger

logger = setup_logger(__name__)


class Signal(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class SignalResult:
    ticker: str
    signal: Signal
    score: float
    confidence: str
    component_scores: dict = field(default_factory=dict)
    indicator_values: dict = field(default_factory=dict)
    sentiment: dict = field(default_factory=dict)
    fundamental: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def to_dict(self):
        return {
            "ticker": self.ticker, "signal": self.signal.value,
            "score": round(self.score, 4), "confidence": self.confidence,
            "component_scores": {k: round(v, 4) for k, v in self.component_scores.items()},
            "indicator_values": self.indicator_values,
            "sentiment": self.sentiment,
            "fundamental": self.fundamental,
            "notes": self.notes,
        }


class SignalEngine:
    """
    Multi-factor signal engine.
    Each component scores in [-1, +1]. Final = weighted average.
    BUY if score > buy_threshold, SELL if score < sell_threshold, else HOLD.
    """

    def __init__(self, config_path="config.yaml"):
        if not os.path.isabs(config_path):
            config_path = os.path.join(os.path.dirname(__file__), config_path)
        with open(config_path) as f: cfg = yaml.safe_load(f)
        s = cfg.get("strategy", {})
        i = cfg.get("indicators", {})
        self.weights = s.get("weights", {"rsi": 0.22, "macd": 0.22, "ma_cross": 0.18, "bollinger": 0.13, "sentiment": 0.10, "fundamental": 0.15})
        self.buy_threshold = s.get("thresholds", {}).get("buy", 0.35)
        self.sell_threshold = s.get("thresholds", {}).get("sell", -0.35)
        self.rsi_oversold = i.get("rsi", {}).get("oversold", 30)
        self.rsi_overbought = i.get("rsi", {}).get("overbought", 70)
        logger.info("SignalEngine initialized.")

    def _score_rsi(self, rsi, notes):
        if rsi is None: return 0.0
        if rsi < self.rsi_oversold: notes.append(f"RSI={rsi:.1f} — deeply oversold (strong bullish)"); return 1.0
        elif rsi < 45: notes.append(f"RSI={rsi:.1f} — mildly oversold (bullish)"); return 0.5
        elif rsi <= 55: notes.append(f"RSI={rsi:.1f} — neutral zone"); return 0.0
        elif rsi <= self.rsi_overbought: notes.append(f"RSI={rsi:.1f} — mildly overbought (bearish)"); return -0.5
        else: notes.append(f"RSI={rsi:.1f} — deeply overbought (strong bearish)"); return -1.0

    def _score_macd(self, line, signal, hist, notes):
        if line is None or signal is None: return 0.0
        score = 0.5 if line > signal else -0.5
        if line > signal: notes.append("MACD line above signal (bullish)")
        else: notes.append("MACD line below signal (bearish)")
        if hist is not None: score += 0.5 if hist > 0 else -0.5
        return max(-1.0, min(1.0, score))

    def _score_ma_cross(self, close, sma_s, sma_l, notes):
        if sma_s is None or sma_l is None: return 0.0
        score = 1.0 if sma_s > sma_l else -1.0
        label = "Golden Cross" if sma_s > sma_l else "Death Cross"
        notes.append(f"{label}: SMA_short={sma_s:.2f}, SMA_long={sma_l:.2f}")
        if close > sma_s and close > sma_l: notes.append(f"Price({close:.2f}) above both MAs — trend confirmed")
        elif close < sma_s and close < sma_l: notes.append(f"Price({close:.2f}) below both MAs — downtrend confirmed")
        return score

    def _score_bollinger(self, bb_pct, bb_width, notes):
        if bb_pct is None: return 0.0
        if bb_pct < 0.1: notes.append(f"Near lower BB (bb_pct={bb_pct:.2f}) — oversold"); return 1.0
        elif bb_pct < 0.3: notes.append(f"Lower BB zone (bb_pct={bb_pct:.2f}) — mild bullish"); return 0.4
        elif bb_pct > 0.9: notes.append(f"Near upper BB (bb_pct={bb_pct:.2f}) — overbought"); return -1.0
        elif bb_pct > 0.7: notes.append(f"Upper BB zone (bb_pct={bb_pct:.2f}) — mild bearish"); return -0.4
        else: notes.append(f"BB mid-zone (bb_pct={bb_pct:.2f}) — neutral"); return 0.0

    def _score_sentiment(self, score, notes):
        label = "positive" if score > 0.05 else ("negative" if score < -0.05 else "neutral")
        notes.append(f"Sentiment: {label} (score={score:.4f})")
        return score

    def _score_fundamental(self, fundamental, notes):
        score = float(fundamental.get("score", 0.0))
        label = fundamental.get("label", "neutral")
        notes.append(f"Fundamental: {label} (score={score:.4f})")
        return max(-1.0, min(1.0, score))

    def _confidence(self, score):
        a = abs(score)
        return "HIGH" if a >= 0.65 else ("MEDIUM" if a >= 0.35 else "LOW")

    def _regime_aware_weights(self, iv: dict):
        """Adjust component weights based on detected market regime."""
        w = dict(self.weights)
        close = float(iv.get("close") or 0.0)
        atr = float(iv.get("atr") or 0.0)
        sma_s = iv.get("sma_short")
        sma_l = iv.get("sma_long")
        vol = (atr / close) if close > 0 else 0.0
        trending = (sma_s is not None and sma_l is not None and abs(float(sma_s) - float(sma_l)) / max(1e-9, close) > 0.01)
        if vol > 0.03:
            w["bollinger"] = w.get("bollinger", 0.0) + 0.08
            w["sentiment"] = max(0.02, w.get("sentiment", 0.0) - 0.03)
        if trending:
            w["ma_cross"] = w.get("ma_cross", 0.0) + 0.08
            w["rsi"] = max(0.05, w.get("rsi", 0.0) - 0.04)
        else:
            w["rsi"] = w.get("rsi", 0.0) + 0.06
            w["macd"] = max(0.05, w.get("macd", 0.0) - 0.03)
        return w

    def final_signal(self, ticker: str, indicator_values: dict, sentiment: dict, fundamental: Optional[dict] = None, regime_aware: bool = True) -> SignalResult:
        """
        Compute weighted signal from indicators + sentiment.

        Args:
            ticker: Stock symbol.
            indicator_values: Output of TechnicalAnalyzer.get_latest_signals().
            sentiment: Output of SentimentAnalyzer.analyze().

        Returns:
            SignalResult with BUY/SELL/HOLD, score, confidence, and notes.
        """
        notes = []
        cs = {}
        iv = indicator_values

        cs["rsi"] = self._score_rsi(iv.get("rsi"), notes)
        cs["macd"] = self._score_macd(iv.get("macd_line"), iv.get("macd_signal"), iv.get("macd_histogram"), notes)
        cs["ma_cross"] = self._score_ma_cross(iv.get("close", 0), iv.get("sma_short"), iv.get("sma_long"), notes)
        cs["bollinger"] = self._score_bollinger(iv.get("bb_pct"), iv.get("bb_width"), notes)
        cs["sentiment"] = self._score_sentiment(sentiment.get("score", 0.0), notes)
        cs["fundamental"] = self._score_fundamental(fundamental or {"score": 0.0, "label": "neutral"}, notes)

        active_weights = self._regime_aware_weights(iv) if regime_aware else self.weights
        tw = sum(active_weights.get(k, 0) for k in cs)
        final = sum(cs[k] * active_weights.get(k, 0) for k in cs) / tw if tw > 0 else 0.0
        notes.append("Regime-aware weighting active." if regime_aware else "Static weighting active.")

        signal = Signal.BUY if final >= self.buy_threshold else (Signal.SELL if final <= self.sell_threshold else Signal.HOLD)
        conf = self._confidence(final)

        logger.info(f"{ticker} → {signal.value} | score={final:.4f} | confidence={conf}")
        return SignalResult(ticker=ticker, signal=signal, score=final, confidence=conf,
                            component_scores=cs, indicator_values=iv, sentiment=sentiment, fundamental=(fundamental or {}), notes=notes)
