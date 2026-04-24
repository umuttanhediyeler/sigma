"""data.py — Market Data Layer. yfinance wrapper with caching and validation."""

import time, hashlib, pickle, os
import json
from urllib.parse import quote as urlquote
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from datetime import datetime, timezone
from typing import Optional, Dict, Any
import pandas as pd
import yfinance as yf
import yaml
from logger import setup_logger

logger = setup_logger(__name__)


def load_config(path="config.yaml") -> Dict[str, Any]:
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(__file__), path)
    with open(path) as f:
        return yaml.safe_load(f)


class DiskCache:
    """Pickle-based disk cache with TTL."""
    def __init__(self, cache_dir=".cache", ttl=300):
        self.cache_dir = cache_dir
        self.ttl = ttl
        os.makedirs(cache_dir, exist_ok=True)

    def _path(self, key):
        return os.path.join(self.cache_dir, hashlib.md5(key.encode()).hexdigest() + ".pkl")

    def get(self, key):
        p = self._path(key)
        if not os.path.exists(p): return None
        if time.time() - os.path.getmtime(p) > self.ttl:
            os.remove(p); return None
        with open(p, "rb") as f: return pickle.load(f)

    def set(self, key, value):
        with open(self._path(key), "wb") as f: pickle.dump(value, f)


class MarketDataClient:
    """
    Unified yfinance client with caching.
    All DataFrames returned with lowercase column names.
    """
    def __init__(self, config_path="config.yaml"):
        cfg = load_config(config_path).get("data", {})
        self.default_period = cfg.get("default_period", "1y")
        self.default_interval = cfg.get("default_interval", "1d")
        self.intraday_interval = cfg.get("intraday_interval", "5m")
        self.intraday_period = cfg.get("intraday_period", "5d")
        cache_enabled = cfg.get("cache_enabled", True)
        self._cache = DiskCache(ttl=cfg.get("cache_ttl_seconds", 300)) if cache_enabled else None
        self._usd_try_cache: Optional[tuple] = None  # (monotonic_time, rate)
        logger.info("MarketDataClient initialized.")

    @staticmethod
    def normalize_listing_ticker(raw: str, exchange: str = "us") -> str:
        """
        Map UI symbol + exchange to Yahoo symbol.
        BIST names use .IS (e.g. THYAO.IS). US keeps the symbol as entered.
        """
        s = (raw or "").strip().upper()
        if not s:
            return s
        ex = (exchange or "us").strip().lower()
        if ex in ("bist", "tr", "istanbul", "turkey", "xbist"):
            if s.endswith(".IS"):
                return s
            if "." in s:
                return s
            return f"{s}.IS"
        return s

    def get_usd_try_rate(self) -> Optional[float]:
        """TRY per 1 USD (USDTRY=X). Cached briefly to limit API calls."""
        now = time.time()
        if self._usd_try_cache is not None:
            ts, rate = self._usd_try_cache
            if now - ts < 120 and rate and rate > 0:
                return float(rate)
        try:
            tk = yf.Ticker("USDTRY=X")
            lp = None
            fi = tk.fast_info
            if hasattr(fi, "get"):
                lp = fi.get("lastPrice") or fi.get("regularMarketPrice")
            if lp is None:
                lp = getattr(fi, "last_price", None)
            if lp is not None and pd.notna(lp) and float(lp) > 0:
                r = float(lp)
                self._usd_try_cache = (now, r)
                return r
            h = tk.history(period="5d", interval="1d")
            if h is not None and not h.empty:
                col = "Close" if "Close" in h.columns else h.columns[0]
                r = float(h[col].iloc[-1])
                if r > 0:
                    self._usd_try_cache = (now, r)
                    return r
        except Exception as e:
            logger.debug("USDTRY rate: %s", e)
        return None

    def _infer_quote_currency(self, ticker_upper: str, meta_or_none: Optional[Dict] = None) -> str:
        if meta_or_none:
            c = meta_or_none.get("currency")
            if c:
                return str(c).upper()
        if ticker_upper.endswith(".IS"):
            return "TRY"
        return "USD"

    def _finalize_quote_dict(self, out: Dict[str, Any], currency: Optional[str] = None) -> Dict[str, Any]:
        t = out.get("ticker") or ""
        ccy = (currency or out.get("instrument_currency") or self._infer_quote_currency(t, None)).upper()
        out["instrument_currency"] = ccy
        r = self.get_usd_try_rate()
        out["usd_try"] = round(float(r), 8) if r and r > 0 else None
        return out

    def _yf_currency(self, tk: Any, ticker_upper: str) -> str:
        if ticker_upper.endswith(".IS"):
            return "TRY"
        try:
            fi = tk.fast_info
            if hasattr(fi, "get"):
                c = fi.get("currency")
                if c:
                    return str(c).upper()
        except Exception:
            pass
        try:
            inf = tk.info or {}
            c = inf.get("currency")
            if c:
                return str(c).upper()
        except Exception:
            pass
        return "USD"

    def _normalize(self, df):
        df.columns = [c.lower() for c in df.columns]
        return df.dropna(how="all").sort_index()

    def get_historical(self, ticker, period=None, interval=None, start=None, end=None):
        """Fetch OHLCV bars. Returns DataFrame with open/high/low/close/volume columns."""
        period = period or self.default_period
        interval = interval or self.default_interval
        key = f"hist_{ticker}_{period}_{interval}_{start}_{end}"
        if self._cache:
            cached = self._cache.get(key)
            if cached is not None:
                logger.debug(f"Cache hit: {key}"); return cached
        logger.info(f"Fetching {ticker} | period={period} interval={interval}")
        try:
            tkr = yf.Ticker(ticker)
            df = tkr.history(start=start, end=end, interval=interval) if start else tkr.history(period=period, interval=interval)
            if df.empty: raise ValueError(f"No data for '{ticker}'.")
            df = self._normalize(df)
            logger.info(f"Fetched {len(df)} rows for {ticker}.")
            if self._cache: self._cache.set(key, df)
            return df
        except Exception as e:
            logger.error(f"Failed fetching {ticker}: {e}"); raise

    def get_intraday(self, ticker):
        """Fetch 5m intraday bars (5d default)."""
        return self.get_historical(ticker, period=self.intraday_period, interval=self.intraday_interval)

    def get_info(self, ticker) -> Dict[str, Any]:
        """Fetch fundamental company metadata."""
        key = f"info_{ticker}"
        if self._cache:
            cached = self._cache.get(key)
            if cached: return cached
        try:
            info = yf.Ticker(ticker).info
            if self._cache: self._cache.set(key, info)
            return info
        except Exception as e:
            logger.warning(f"Could not fetch info for {ticker}: {e}"); return {}

    def get_news(self, ticker, limit: int = 5):
        """Fetch latest news headlines with links and sources."""
        key = f"news_{ticker}_{limit}"
        if self._cache:
            cached = self._cache.get(key)
            if cached:
                return cached
        out = []
        try:
            items = yf.Ticker(ticker).news or []
            for n in items[:limit]:
                content = n.get("content", {}) if isinstance(n, dict) else {}
                out.append({
                    "title": content.get("title") or n.get("title") or "",
                    "source": content.get("provider", {}).get("displayName") or n.get("publisher") or "Unknown",
                    "url": content.get("canonicalUrl", {}).get("url") or n.get("link") or "",
                    "published_at": content.get("pubDate") or n.get("providerPublishTime"),
                })
            if self._cache:
                self._cache.set(key, out)
            return out
        except Exception as e:
            logger.warning(f"Could not fetch news for {ticker}: {e}")
            return []

    def get_announcements(self, ticker: str, limit: int = 6):
        """
        Return important known/expected announcements affecting decisions.
        Includes sector-sensitive placeholders (e.g., FDA for healthcare).
        """
        info = self.get_info(ticker)
        sector = (info.get("sector") or "").lower()
        items = []
        if "health" in sector or "pharma" in sector or "biotech" in sector:
            items.extend([
                {"type": "expected", "title": "FDA Advisory / PDUFA Window", "source": "FDA", "impact": "high"},
                {"type": "expected", "title": "Clinical Trial Data Readout", "source": "Company / Clinical Registry", "impact": "high"},
            ])
        items.extend([
            {"type": "expected", "title": "FOMC Rate Decision", "source": "Federal Reserve", "impact": "high"},
            {"type": "expected", "title": "CPI Inflation Release", "source": "BLS", "impact": "high"},
            {"type": "expected", "title": "Earnings Date / Guidance", "source": "Company IR", "impact": "high"},
            {"type": "expected", "title": "SEC Material Filing (8-K/10-Q/10-K)", "source": "SEC EDGAR", "impact": "medium"},
        ])
        return items[:limit]

    def _yahoo_chart_live_quote(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Yahoo Finance chart API (same source as their live chart).
        Uses regularMarketPrice when Yahoo provides it (updates between 1m bars); else last bar close.
        """
        t = ticker.upper()
        sym = urlquote(t, safe="")
        for rng in ("1d", "5d"):
            url = (
                f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
                f"?interval=1m&range={rng}&includePrePost=true"
            )
            try:
                req = Request(
                    url,
                    headers={
                        "User-Agent": (
                            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                        )
                    },
                )
                with urlopen(req, timeout=12) as resp:
                    payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            except HTTPError as e:
                code = getattr(e, "code", None)
                logger.warning("Yahoo chart quote HTTP %s for %s (%s)", code, t, rng)
                if code == 429:
                    return None
                continue
            except URLError as e:
                logger.warning("Yahoo chart quote URL error for %s (%s): %s", t, rng, e)
                continue
            except Exception as e:
                logger.warning("Yahoo chart quote failed for %s (%s): %s", t, rng, e)
                continue

            chart = payload.get("chart") or {}
            if chart.get("error"):
                logger.debug("Yahoo chart error for %s (%s): %s", t, rng, chart.get("error"))
                continue
            results = chart.get("result") or []
            if not results:
                continue
            res = results[0]
            meta = res.get("meta") or {}

            prev = meta.get("previousClose")
            if prev is None:
                prev = meta.get("chartPreviousClose")
            prev_f = float(prev) if prev is not None and pd.notna(prev) else None

            series_last = None
            quotes = (res.get("indicators") or {}).get("quote") or []
            if quotes:
                closes = quotes[0].get("close") or []
                for v in reversed(closes):
                    if v is not None and pd.notna(v):
                        series_last = float(v)
                        break

            rmp = meta.get("regularMarketPrice")
            if rmp is not None and pd.notna(rmp):
                rmp = float(rmp)
            else:
                rmp = None

            # Headline price tracks the tape between bar closes; fall back to last 1m close.
            last = None
            if rmp is not None and rmp > 0:
                last = rmp
            elif series_last is not None and series_last > 0:
                last = series_last

            if last is None or last <= 0:
                continue
            if prev_f is None or prev_f <= 0:
                prev_f = last

            ch = last - prev_f
            pct = (ch / prev_f * 100.0) if prev_f else 0.0
            ic = self._infer_quote_currency(t, meta)
            return self._finalize_quote_dict(
                {
                    "ticker": t,
                    "price": round(float(last), 8),
                    "previous_close": round(float(prev_f), 8),
                    "change": round(float(ch), 8),
                    "change_pct": round(float(pct), 6),
                },
                currency=ic,
            )
        return None

    def get_live_quote(self, ticker: str) -> Dict[str, Any]:
        """
        Last traded price vs prior session close.
        Uses Yahoo chart API first (same feed as Yahoo's live chart), then yfinance fallback.
        """
        t = ticker.upper()
        y = self._yahoo_chart_live_quote(t)
        if y:
            return y

        tk = yf.Ticker(t)
        ccy_hint = self._yf_currency(tk, t)
        last = None
        prev = None
        try:
            idf = tk.history(period="5d", interval="1m", prepost=True, auto_adjust=True)
            if idf is not None and not idf.empty:
                idf = self._normalize(idf)
                if "close" in idf.columns:
                    v = float(idf["close"].iloc[-1])
                    if v > 0:
                        last = v
        except Exception as e:
            logger.debug(f"yfinance 1m quote for {t}: {e}")

        try:
            fi = tk.fast_info
            lp = None
            if hasattr(fi, "get"):
                lp = fi.get("lastPrice")
            if lp is None:
                lp = getattr(fi, "last_price", None) or getattr(fi, "lastPrice", None)
            if lp is not None and pd.notna(lp) and (last is None or last <= 0):
                last = float(lp)
            elif lp is not None and pd.notna(lp) and last is not None and last > 0:
                lp_f = float(lp)
                thr = max(1e-6, abs(last) * 1e-6)
                if abs(lp_f - last) > thr:
                    last = lp_f
            prev_raw = None
            if hasattr(fi, "get"):
                prev_raw = fi.get("regularMarketPreviousClose") or fi.get("previous_close")
            if prev_raw is None:
                prev_raw = getattr(fi, "regular_market_previous_close", None) or getattr(
                    fi, "previous_close", None
                )
            if prev_raw is not None and pd.notna(prev_raw):
                prev = float(prev_raw)
        except Exception as e:
            logger.debug(f"fast_info quote path failed for {t}: {e}")

        if last is None or last <= 0:
            df = tk.history(period="5d", interval="1d")
            if df is None or df.empty:
                df = tk.history(period="1mo", interval="1d")
            if df is None or df.empty:
                raise ValueError(f"No quote data for '{t}'.")
            df = self._normalize(df)
            if "close" not in df.columns:
                raise ValueError(f"No close column for '{t}'.")
            last = float(df["close"].iloc[-1])
            if prev is None or prev <= 0:
                prev = float(df["close"].iloc[-2]) if len(df) > 1 else last

        if prev is None or prev <= 0:
            prev = last

        ch = last - prev
        pct = (ch / prev * 100.0) if prev else 0.0
        return self._finalize_quote_dict(
            {
                "ticker": t,
                "price": round(float(last), 8),
                "previous_close": round(float(prev), 8),
                "change": round(float(ch), 8),
                "change_pct": round(float(pct), 6),
            },
            currency=ccy_hint,
        )

    def get_multiple(self, tickers, period=None, interval=None) -> Dict[str, pd.DataFrame]:
        """Batch fetch for multiple tickers. Returns {ticker: DataFrame}."""
        results = {}
        for t in tickers:
            try: results[t] = self.get_historical(t, period, interval)
            except Exception as e: logger.error(f"Skipping {t}: {e}")
        return results

    def compute_liquidity_metrics(self, df: pd.DataFrame, lookback: int = 20) -> Dict[str, Any]:
        """Average dollar volume and simple liquidity flag from OHLCV."""
        cfg = load_config().get("risk_guards", {})
        threshold = float(cfg.get("min_avg_dollar_volume_20d", 5_000_000))
        if df is None or df.empty or "close" not in df.columns or "volume" not in df.columns:
            return {
                "avg_dollar_volume": None,
                "threshold_usd": threshold,
                "liquidity_ok": None,
                "lookback_bars": lookback,
            }
        tail = df.tail(min(lookback, len(df)))
        dv = (tail["close"].astype(float) * tail["volume"].astype(float)).mean()
        dv_f = float(dv) if pd.notna(dv) else None
        ok = dv_f is not None and dv_f >= threshold
        return {
            "avg_dollar_volume": round(dv_f, 2) if dv_f is not None else None,
            "threshold_usd": threshold,
            "liquidity_ok": ok if dv_f is not None else None,
            "lookback_bars": len(tail),
        }

    def get_earnings_guard(self, ticker: str) -> Dict[str, Any]:
        """
        Next earnings date (if available) and blackout vs config windows.
        """
        cfg = load_config().get("risk_guards", {})
        days_before = int(cfg.get("earnings_blackout_days_before", 3))
        days_after = int(cfg.get("earnings_blackout_days_after", 1))
        t = ticker.upper()
        out: Dict[str, Any] = {
            "ticker": t,
            "next_earnings_date": None,
            "days_until": None,
            "days_since": None,
            "blackout": False,
            "blackout_reason": None,
            "source": "none",
        }
        try:
            tk = yf.Ticker(t)
            ed = tk.get_earnings_dates(limit=8)
            if ed is None or getattr(ed, "empty", True):
                return out
            now = pd.Timestamp.now(tz=timezone.utc).tz_convert(None).normalize()
            raw_idx = pd.DatetimeIndex(pd.to_datetime(ed.index))
            if raw_idx.tz is not None:
                raw_idx = raw_idx.tz_convert("UTC").tz_localize(None)
            idx = raw_idx.normalize()
            future_mask = idx > now
            past_mask = idx <= now
            if future_mask.any():
                next_dt = idx[future_mask].min()
                delta = (next_dt - now).days
                out["next_earnings_date"] = str(next_dt.date())
                out["days_until"] = int(delta)
                out["source"] = "yfinance"
                if 0 <= delta <= days_before:
                    out["blackout"] = True
                    out["blackout_reason"] = f"Within {days_before} calendar day(s) before reported earnings window."
            if past_mask.any() and not out["blackout"]:
                last_dt = idx[past_mask].max()
                since = (now - last_dt).days
                out["days_since"] = int(since)
                if since <= days_after:
                    out["blackout"] = True
                    out["blackout_reason"] = (
                        f"Within {days_after} calendar day(s) after earnings (gap/volatility risk)."
                    )
        except Exception as e:
            logger.warning(f"Earnings guard failed for {t}: {e}")
            out["source"] = "error"
            out["error"] = str(e)
        return out
