"""
indicators.py — Technical Analysis Module.
Computes RSI, MACD, SMA, EMA, Bollinger Bands, ATR, Stochastic, VWAP.
"""

import pandas as pd
import numpy as np
import os
import yaml
from logger import setup_logger

logger = setup_logger(__name__)


def load_indicator_config(path="config.yaml"):
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(__file__), path)
    with open(path) as f: return yaml.safe_load(f).get("indicators", {})


def add_rsi(df, period=14):
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period-1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period-1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df[f"rsi_{period}"] = 100 - (100 / (1 + rs))
    logger.debug(f"RSI({period}) computed.")
    return df


def add_macd(df, fast=12, slow=26, signal=9):
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
    df["macd_line"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd_line"].ewm(span=signal, adjust=False).mean()
    df["macd_histogram"] = df["macd_line"] - df["macd_signal"]
    logger.debug(f"MACD({fast},{slow},{signal}) computed.")
    return df


def add_sma(df, short=20, long=50):
    df[f"sma_{short}"] = df["close"].rolling(short).mean()
    df[f"sma_{long}"] = df["close"].rolling(long).mean()
    logger.debug(f"SMA({short},{long}) computed.")
    return df


def add_ema(df, short=12, long=26):
    df[f"ema_{short}"] = df["close"].ewm(span=short, adjust=False).mean()
    df[f"ema_{long}"] = df["close"].ewm(span=long, adjust=False).mean()
    logger.debug(f"EMA({short},{long}) computed.")
    return df


def add_bollinger_bands(df, period=20, std_dev=2.0):
    r = df["close"].rolling(period)
    df["bb_middle"] = r.mean()
    std = r.std()
    df["bb_upper"] = df["bb_middle"] + std_dev * std
    df["bb_lower"] = df["bb_middle"] - std_dev * std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_middle"]
    df["bb_pct"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
    logger.debug(f"Bollinger Bands({period},{std_dev}) computed.")
    return df


def add_atr(df, period=14):
    hl = df["high"] - df["low"]
    hc = (df["high"] - df["close"].shift()).abs()
    lc = (df["low"] - df["close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df[f"atr_{period}"] = tr.ewm(com=period-1, min_periods=period).mean()
    logger.debug(f"ATR({period}) computed.")
    return df


def add_vwap(df):
    tp = (df["high"] + df["low"] + df["close"]) / 3
    df["vwap"] = (tp * df["volume"]).cumsum() / df["volume"].cumsum()
    return df


def add_stochastic(df, k_period=14, d_period=3):
    low_min = df["low"].rolling(k_period).min()
    high_max = df["high"].rolling(k_period).max()
    df["stoch_k"] = 100 * (df["close"] - low_min) / (high_max - low_min)
    df["stoch_d"] = df["stoch_k"].rolling(d_period).mean()
    logger.debug(f"Stochastic computed.")
    return df


class TechnicalAnalyzer:
    """Orchestrates all indicators on an OHLCV DataFrame."""

    def __init__(self, config_path="config.yaml"):
        self.cfg = load_indicator_config(config_path)
        logger.info("TechnicalAnalyzer initialized.")

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all indicators. Returns enriched DataFrame."""
        if df.empty: raise ValueError("Input DataFrame is empty.")
        df = df.copy()
        c = self.cfg
        df = add_rsi(df, c.get("rsi", {}).get("period", 14))
        df = add_macd(df, c.get("macd", {}).get("fast", 12), c.get("macd", {}).get("slow", 26), c.get("macd", {}).get("signal", 9))
        df = add_sma(df, c.get("sma", {}).get("short", 20), c.get("sma", {}).get("long", 50))
        df = add_ema(df, c.get("ema", {}).get("short", 12), c.get("ema", {}).get("long", 26))
        df = add_bollinger_bands(df, c.get("bollinger", {}).get("period", 20), c.get("bollinger", {}).get("std_dev", 2.0))
        df = add_atr(df, c.get("atr", {}).get("period", 14))
        df = add_stochastic(df)
        logger.info(f"All indicators computed. Shape: {df.shape}")
        return df

    def get_latest_signals(self, df: pd.DataFrame) -> dict:
        """Extract latest bar indicator values as flat dict."""
        row = df.iloc[-1]
        c = self.cfg
        return {
            "close": row["close"],
            "rsi": row.get(f"rsi_{c.get('rsi',{}).get('period',14)}"),
            "macd_line": row.get("macd_line"),
            "macd_signal": row.get("macd_signal"),
            "macd_histogram": row.get("macd_histogram"),
            "sma_short": row.get(f"sma_{c.get('sma',{}).get('short',20)}"),
            "sma_long": row.get(f"sma_{c.get('sma',{}).get('long',50)}"),
            "ema_short": row.get(f"ema_{c.get('ema',{}).get('short',12)}"),
            "ema_long": row.get(f"ema_{c.get('ema',{}).get('long',26)}"),
            "bb_upper": row.get("bb_upper"),
            "bb_lower": row.get("bb_lower"),
            "bb_pct": row.get("bb_pct"),
            "bb_width": row.get("bb_width"),
            "stoch_k": row.get("stoch_k"),
            "stoch_d": row.get("stoch_d"),
            "atr": row.get(f"atr_{c.get('atr',{}).get('period',14)}"),
        }
