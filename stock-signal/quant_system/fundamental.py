"""
fundamental.py — Fundamental Analysis Module.
Scores core valuation/profitability/quality signals from yfinance company info.
"""

from dataclasses import dataclass
from typing import Dict, Any
import os
import yaml
from logger import setup_logger

logger = setup_logger(__name__)


def load_fundamental_config(path="config.yaml"):
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(__file__), path)
    with open(path) as f:
        return yaml.safe_load(f).get("fundamental", {})


@dataclass
class FundamentalResult:
    score: float
    label: str
    metrics: Dict[str, Any]
    notes: list

    def to_dict(self):
        return {
            "score": round(self.score, 4),
            "label": self.label,
            "metrics": self.metrics,
            "notes": self.notes,
        }


class FundamentalAnalyzer:
    """Computes a normalized fundamental score in [-1, +1]."""

    def __init__(self, config_path="config.yaml"):
        cfg = load_fundamental_config(config_path)
        self.pe_good_max = cfg.get("pe_good_max", 18.0)
        self.pe_bad_min = cfg.get("pe_bad_min", 35.0)
        self.pb_good_max = cfg.get("pb_good_max", 3.0)
        self.pb_bad_min = cfg.get("pb_bad_min", 8.0)
        self.margin_good = cfg.get("margin_good", 0.20)
        self.margin_bad = cfg.get("margin_bad", 0.05)
        self.debt_good_max = cfg.get("debt_to_equity_good_max", 70.0)
        self.debt_bad_min = cfg.get("debt_to_equity_bad_min", 200.0)
        self.roe_good = cfg.get("roe_good", 0.15)
        self.roe_bad = cfg.get("roe_bad", 0.05)
        logger.info("FundamentalAnalyzer initialized.")

    def _band_score(self, value, good, bad, lower_better=False):
        if value is None:
            return 0.0
        try:
            v = float(value)
        except Exception:
            return 0.0
        if lower_better:
            if v <= good:
                return 1.0
            if v >= bad:
                return -1.0
            return 1.0 - ((v - good) / (bad - good)) * 2.0
        if v >= good:
            return 1.0
        if v <= bad:
            return -1.0
        return -1.0 + ((v - bad) / (good - bad)) * 2.0

    def analyze(self, info: Dict[str, Any]) -> FundamentalResult:
        if not info:
            return FundamentalResult(score=0.0, label="neutral", metrics={}, notes=["No fundamental data available"])

        pe = info.get("trailingPE")
        pb = info.get("priceToBook")
        margin = info.get("profitMargins")
        dte = info.get("debtToEquity")
        roe = info.get("returnOnEquity")

        parts = {
            "valuation_pe": self._band_score(pe, self.pe_good_max, self.pe_bad_min, lower_better=True),
            "valuation_pb": self._band_score(pb, self.pb_good_max, self.pb_bad_min, lower_better=True),
            "profit_margin": self._band_score(margin, self.margin_good, self.margin_bad, lower_better=False),
            "debt_to_equity": self._band_score(dte, self.debt_good_max, self.debt_bad_min, lower_better=True),
            "roe": self._band_score(roe, self.roe_good, self.roe_bad, lower_better=False),
        }
        score = sum(parts.values()) / len(parts)
        label = "bullish" if score >= 0.2 else ("bearish" if score <= -0.2 else "neutral")

        notes = [
            f"P/E={pe if pe is not None else 'N/A'}",
            f"P/B={pb if pb is not None else 'N/A'}",
            f"Profit margin={margin if margin is not None else 'N/A'}",
            f"Debt/Equity={dte if dte is not None else 'N/A'}",
            f"ROE={roe if roe is not None else 'N/A'}",
        ]

        metrics = {
            "trailingPE": pe,
            "priceToBook": pb,
            "profitMargins": margin,
            "debtToEquity": dte,
            "returnOnEquity": roe,
            "marketCap": info.get("marketCap"),
            "sector": info.get("sector"),
            "longName": info.get("longName") or info.get("shortName"),
        }
        return FundamentalResult(score=score, label=label, metrics=metrics, notes=notes)
