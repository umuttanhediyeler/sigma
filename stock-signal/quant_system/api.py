"""
api.py — FastAPI REST Layer.
Run: uvicorn api:app --host 0.0.0.0 --port 8000 --reload
Docs: http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import traceback
import os
import math
import pandas as pd
import numpy as np
from data import MarketDataClient, load_config
from indicators import TechnicalAnalyzer
from sentiment import SentimentAnalyzer
from fundamental import FundamentalAnalyzer
from strategy import SignalEngine
from backtest import Backtester
from journal_store import append_entry, read_entries, update_entry_outcome
from logger import setup_logger

logger = setup_logger(__name__)
app = FastAPI(title="SIGMA API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

data_client = MarketDataClient()
tech_analyzer = TechnicalAnalyzer()
sent_analyzer = SentimentAnalyzer()
fund_analyzer = FundamentalAnalyzer()
signal_engine = SignalEngine()
backtester = Backtester()


def _parse_exchange(exchange: Optional[str]) -> str:
    e = (exchange or "us").strip().lower()
    if e in ("bist", "tr", "istanbul", "turkey", "xbist"):
        return "bist"
    return "us"


def _resolve_ticker(ticker: str, exchange: Optional[str] = None) -> str:
    return data_client.normalize_listing_ticker(ticker, _parse_exchange(exchange))


def _resolve_peers_csv(peers: Optional[str], exchange: Optional[str]) -> Optional[str]:
    if not peers or not str(peers).strip():
        return peers
    ex = _parse_exchange(exchange)
    out = [
        data_client.normalize_listing_ticker(p.strip(), ex)
        for p in str(peers).split(",")
        if p.strip()
    ]
    return ",".join(out) if out else None


def _safe_num(value):
    """Convert NaN/inf values to None for JSON-safe responses."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else None
    return value


def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(x) for x in obj]
    return _safe_num(obj)


def _compute_mtf(ticker: str):
    """Simple multi-timeframe confirmation block for UI."""
    frames = [
        {"name": "Execution", "period": "5d", "interval": "15m"},
        {"name": "Trigger", "period": "1mo", "interval": "1h"},
        {"name": "Trend", "period": "6mo", "interval": "1d"},
    ]
    out = []
    for f in frames:
        try:
            df = data_client.get_historical(ticker, period=f["period"], interval=f["interval"])
            iv = _sanitize(tech_analyzer.get_latest_signals(tech_analyzer.run(df)))
            sent = {"score": 0.0, "label": "neutral"}
            sig = signal_engine.final_signal(ticker, iv, sent, {"score": 0.0, "label": "neutral"}).to_dict()
            out.append({
                "frame": f["name"],
                "period": f["period"],
                "interval": f["interval"],
                "signal": sig.get("signal", "HOLD"),
                "score": sig.get("score", 0.0),
            })
        except Exception:
            out.append({
                "frame": f["name"],
                "period": f["period"],
                "interval": f["interval"],
                "signal": "HOLD",
                "score": 0.0,
            })
    avg_score = sum(float(x["score"]) for x in out) / len(out) if out else 0.0
    aligned = len({x["signal"] for x in out}) == 1 if out else False
    return {
        "rows": out,
        "avg_score": round(avg_score, 4),
        "alignment": "ALIGNED" if aligned else "MIXED",
    }


def _predict_next_move(indicator_values: dict, score: float, period: str, interval: str):
    """
    Probabilistic next-move projection.
    NOTE: Markets are stochastic; this is confidence-based, not certainty.
    """
    rsi = float(indicator_values.get("rsi") or 50.0)
    macd = float(indicator_values.get("macd_histogram") or 0.0)
    bb = float(indicator_values.get("bb_pct") or 0.5)
    atr = float(indicator_values.get("atr") or 0.0)
    close = float(indicator_values.get("close") or 1.0)

    momentum = (macd * 8.0) + ((50.0 - rsi) / 50.0) + ((0.5 - bb) * 1.2) + (score * 1.5)
    direction = "UP" if momentum > 0 else "DOWN"
    confidence_raw = min(0.92, max(0.50, 0.55 + abs(momentum) * 0.08))
    risk = min(1.0, atr / max(0.0001, close))

    expected_move_pct = min(8.0, max(0.3, (risk * 100.0 * 1.8)))
    target_pct = expected_move_pct if direction == "UP" else -expected_move_pct

    horizon_text = f"{period}/{interval}"
    return {
        "direction": direction,
        "confidence": round(confidence_raw, 4),
        "expected_move_pct": round(target_pct, 3),
        "horizon": horizon_text,
        "note": "High-confidence projection, not guaranteed certainty.",
    }


def _build_stress_scenarios(reference_price: float, shocks: Optional[List[float]] = None):
    """Linear price shocks vs reference close (included in /analyze for UI; no extra round-trip)."""
    if reference_price is None or not math.isfinite(reference_price) or reference_price <= 0:
        return None
    sh = shocks if shocks is not None else [-15.0, -10.0, -5.0, -2.0, 0.0, 2.0, 5.0, 10.0, 15.0]
    rows = []
    for s in sh:
        new_px = reference_price * (1.0 + float(s) / 100.0)
        rows.append({"shock_pct": round(float(s), 4), "price": round(new_px, 4)})
    return {
        "reference_price": round(float(reference_price), 4),
        "rows": rows,
        "disclaimer": "Linear mark-to-market only; gaps, borrow, and liquidity not modeled.",
    }


def _compute_calibration_and_drift(scores: list, outcomes: list):
    if not scores or not outcomes or len(scores) != len(outcomes):
        return {"brier": None, "hit_rate": None, "drift": "UNKNOWN"}
    probs = [max(0.01, min(0.99, 0.5 + 0.45 * float(s))) for s in scores]
    brier = float(np.mean([(p - o) ** 2 for p, o in zip(probs, outcomes)]))
    preds = [1 if p >= 0.5 else 0 for p in probs]
    hit = float(np.mean([1 if p == o else 0 for p, o in zip(preds, outcomes)]))
    recent = probs[-min(20, len(probs)):]
    baseline = probs[:max(1, len(probs) - len(recent))]
    drift_mag = abs(float(np.mean(recent)) - float(np.mean(baseline))) if baseline else 0.0
    drift = "HIGH" if drift_mag > 0.12 else ("MEDIUM" if drift_mag > 0.06 else "LOW")
    return {"brier": round(brier, 5), "hit_rate": round(hit, 4), "drift": drift}


def _calibration_for_ticker(ticker: str, period: str = "2y"):
    """Build calibration/drift diagnostics for a ticker; returns (diagnostics dict | None, error str | None)."""
    t = ticker.upper()
    try:
        df = data_client.get_historical(t, period=period, interval="1d")
        if len(df) < 120:
            return None, "Insufficient history for calibration."
        scores, outcomes = [], []
        for i in range(80, len(df) - 1):
            sl = df.iloc[: i + 1].copy()
            iv = _sanitize(tech_analyzer.get_latest_signals(tech_analyzer.run(sl)))
            sig = signal_engine.final_signal(
                t, iv, {"score": 0.0, "label": "neutral"}, {"score": 0.0, "label": "neutral"}
            ).to_dict()
            nxt_ret = (float(df.iloc[i + 1]["close"]) - float(df.iloc[i]["close"])) / max(
                1e-9, float(df.iloc[i]["close"])
            )
            scores.append(float(sig.get("score", 0.0)))
            outcomes.append(1 if nxt_ret >= 0 else 0)
        diag = _compute_calibration_and_drift(scores, outcomes)
        return {"ticker": t, "samples": len(scores), "diagnostics": diag}, None
    except Exception as e:
        return None, str(e)


def _portfolio_avg_correlation(tickers: list) -> tuple:
    """
    Return (avg_correlation, tickers_used) or (None, []) if insufficient data.
    """
    ticks = [t.upper() for t in tickers][:15]
    if len(ticks) < 2:
        return None, []
    prices = {}
    for t in ticks:
        try:
            df = data_client.get_historical(t, period="1y", interval="1d")
            prices[t] = df["close"]
        except Exception:
            pass
    if len(prices) < 2:
        return None, list(prices.keys())
    px = pd.DataFrame(prices).dropna()
    if len(px) < 60:
        return None, list(prices.keys())
    rets = px.pct_change().dropna()
    corr = rets.corr()
    avg_corr = corr.where(~np.eye(corr.shape[0], dtype=bool)).mean().mean()
    ac = float(avg_corr) if pd.notna(avg_corr) else None
    return ac, list(corr.columns)


def _score_walk_forward_aggregate(agg: dict) -> tuple:
    """Return (points 0-40, detail dict)."""
    if not agg or not agg.get("fold_count"):
        return 8.0, {"status": "weak", "reason": "No walk-forward folds (need longer history)."}
    sharpe = float(agg.get("avg_sharpe") or 0.0)
    dd = abs(float(agg.get("avg_drawdown_pct") or 0.0))
    ret = float(agg.get("avg_return_pct") or 0.0)
    sharpe_n = min(1.0, max(0.0, (sharpe + 0.75) / 2.75))
    dd_n = min(1.0, max(0.0, dd / 35.0))
    ret_n = min(1.0, max(0.0, (ret + 5.0) / 25.0))
    raw = 40.0 * (0.5 * sharpe_n + 0.35 * (1.0 - dd_n) + 0.15 * ret_n)
    return round(min(40.0, max(0.0, raw)), 2), {
        "avg_sharpe": agg.get("avg_sharpe"),
        "avg_drawdown_pct": agg.get("avg_drawdown_pct"),
        "avg_return_pct": agg.get("avg_return_pct"),
        "fold_count": agg.get("fold_count"),
    }


def _score_calibration(diag: dict) -> tuple:
    """Return (points 0-35, detail dict)."""
    if not diag or diag.get("drift") == "UNKNOWN" or diag.get("brier") is None:
        return 11.0, {"status": "unknown", "reason": "Calibration sample unavailable."}
    brier = float(diag["brier"])
    hit = float(diag.get("hit_rate") or 0.0)
    drift = diag.get("drift") or "LOW"
    brier_pts = 20.0 * max(0.0, min(1.0, (0.27 - brier) / 0.14))
    hit_pts = 15.0 * max(0.0, min(1.0, (hit - 0.47) / 0.13))
    sub = brier_pts + hit_pts
    drift_mul = 1.0 if drift == "LOW" else (0.82 if drift == "MEDIUM" else 0.62)
    pts = round(min(35.0, max(0.0, sub * drift_mul)), 2)
    return pts, {"brier": diag.get("brier"), "hit_rate": diag.get("hit_rate"), "drift": drift}


def _score_correlation(avg_corr: Optional[float]) -> tuple:
    """Return (points 0-25, detail dict). Lower average pairwise correlation scores higher."""
    if avg_corr is None:
        return 9.0, {"status": "weak", "reason": "Could not compute correlations."}
    c = float(avg_corr)
    pts = 25.0 * max(0.0, min(1.0, (0.88 - c) / 0.48))
    return round(min(25.0, max(0.0, pts)), 2), {"avg_correlation": round(c, 4)}


def _readiness_label(total: float) -> str:
    if total >= 78:
        return "DEPLOYABLE"
    if total >= 58:
        return "CAUTIOUS"
    if total >= 38:
        return "LIMITED"
    return "NOT_READY"


def compute_investment_readiness(ticker: str, peers: Optional[str] = None) -> dict:
    """
    Single score 0-100 combining walk-forward stability, signal calibration/drift,
    and portfolio correlation hygiene (ticker + optional peers vs SPY).
    """
    t = ticker.upper()
    peer_list = []
    if peers:
        peer_list = [p.strip().upper() for p in peers.split(",") if p.strip()]
    corr_ticks = list(dict.fromkeys([t] + peer_list))
    if len(corr_ticks) < 2:
        corr_ticks.append("SPY")

    wf_block = {"ok": False, "aggregate": {}, "folds_preview": []}
    try:
        df_wf = data_client.get_historical(t, period="5y", interval="1d")
        wf_full = backtester.run_walk_forward(df_wf, t, train_bars=252, test_bars=63, sentiment_score=0.0)
        wf_block["ok"] = True
        wf_block["aggregate"] = wf_full.get("aggregate") or {}
        folds = wf_full.get("folds") or []
        wf_block["folds_preview"] = folds[-3:] if len(folds) > 3 else folds
    except Exception as e:
        wf_block["error"] = str(e)

    cal_block = {"ok": False}
    cal_data, cal_err = _calibration_for_ticker(t, period="2y")
    if cal_data:
        cal_block["ok"] = True
        cal_block.update(cal_data)
    else:
        cal_block["error"] = cal_err

    avg_corr, used = _portfolio_avg_correlation(corr_ticks)
    corr_block = {"tickers_used": used, "avg_correlation": avg_corr}

    wf_pts, wf_detail = _score_walk_forward_aggregate(wf_block.get("aggregate") or {})
    diag = (cal_block.get("diagnostics") or {}) if cal_block.get("ok") else {}
    cal_pts, cal_detail = _score_calibration(diag)
    corr_pts, corr_detail = _score_correlation(avg_corr)

    total = round(min(100.0, wf_pts + cal_pts + corr_pts), 1)
    label = _readiness_label(total)

    notes = []
    if wf_pts < 15:
        notes.append("Walk-forward evidence is weak; extend history or reduce reliance on backtested edges.")
    if cal_pts < 12:
        notes.append("Calibration or drift is uncertain; treat signal probabilities as indicative only.")
    if corr_pts < 10:
        notes.append("High average correlation: portfolio or single-name risk may track the same shocks.")
    if label == "DEPLOYABLE":
        notes.append("Readiness is acceptable for paper/live trial only — not a guarantee of future performance.")
    elif label == "NOT_READY":
        notes.append("Model health checks suggest waiting for cleaner validation before sizing real capital.")

    return _sanitize(
        {
            "ticker": t,
            "readiness_score": total,
            "readiness_label": label,
            "weights_applied": {"walk_forward": 40, "calibration_drift": 35, "correlation": 25},
            "breakdown_points": {
                "walk_forward": wf_pts,
                "calibration_drift": cal_pts,
                "correlation": corr_pts,
            },
            "detail": {
                "walk_forward": wf_detail,
                "calibration": cal_detail,
                "correlation": corr_detail,
            },
            "sources": {
                "walk_forward": wf_block,
                "calibration": cal_block,
                "correlation": corr_block,
            },
            "notes": notes,
        }
    )


class BatchRequest(BaseModel):
    tickers: List[str]
    headlines: Optional[List[str]] = []


class JournalEntryRequest(BaseModel):
    ticker: str
    signal: Optional[str] = None
    score: Optional[float] = None
    note: Optional[str] = ""
    shares: Optional[float] = None
    reference_price: Optional[float] = None
    readiness_label: Optional[str] = None
    timeframe: Optional[str] = None
    snapshot: Optional[dict] = None


class JournalOutcomeRequest(BaseModel):
    entry_id: str
    outcome_note: str
    realized_pnl_usd: Optional[float] = None


def _trade_guards(ticker: str) -> dict:
    """Pre-commitment context: earnings blackout + liquidity vs thresholds."""
    t = ticker.upper()
    issues = []
    earnings = data_client.get_earnings_guard(t)
    if earnings.get("blackout"):
        issues.append(
            {
                "code": "EARNINGS_BLACKOUT",
                "severity": "high",
                "message": earnings.get("blackout_reason") or "Earnings-window blackout active.",
                "detail": {k: v for k, v in earnings.items() if k not in ("blackout", "blackout_reason")},
            }
        )
    liq = {}
    try:
        df_d = data_client.get_historical(t, period="3mo", interval="1d")
        liq = data_client.compute_liquidity_metrics(df_d, lookback=20)
        if liq.get("liquidity_ok") is False:
            issues.append(
                {
                    "code": "LIQUIDITY_LOW",
                    "severity": "medium",
                    "message": (
                        f"20-bar avg dollar volume ~${liq.get('avg_dollar_volume'):,.0f} "
                        f"is below threshold ${liq.get('threshold_usd'):,.0f}."
                    ),
                    "detail": liq,
                }
            )
    except Exception as e:
        liq = {"error": str(e)}
        issues.append(
            {
                "code": "LIQUIDITY_UNKNOWN",
                "severity": "low",
                "message": "Could not verify liquidity from recent history.",
                "detail": {"error": str(e)},
            }
        )
    verdict = "CAUTION" if issues else "CLEAR"
    if any(i.get("severity") == "high" for i in issues):
        verdict = "BLOCK_SUGGESTED"
    return _sanitize(
        {
            "ticker": t,
            "verdict": verdict,
            "earnings": earnings,
            "liquidity": liq,
            "issues": issues,
            "policy": load_config().get("risk_guards", {}),
        }
    )


@app.get("/health")
def health(): return {"status": "ok", "service": "SIGMA API v1.0.0"}


@app.get("/health/data")
def health_data(
    ticker: str = Query("AAPL", description="Ticker used for datasource check"),
    exchange: str = Query("us"),
):
    """
    Check external market data availability for UI status banner.
    """
    t = _resolve_ticker(ticker, exchange)
    try:
        df = data_client.get_historical(t, period="5d")
        return {
            "status": "ok",
            "reachable": True,
            "ticker": t,
            "rows": len(df),
            "message": "Market data source reachable.",
        }
    except Exception as e:
        logger.warning(f"Data health check failed for {t}: {e}")
        return {
            "status": "degraded",
            "reachable": False,
            "ticker": t,
            "rows": 0,
            "message": f"Market data temporarily unavailable: {e}",
        }


@app.get("/ui")
def ui():
    """Serve browser-based dashboard UI."""
    return FileResponse(os.path.join(os.path.dirname(__file__), "ui.html"))


@app.get("/analyze")
def analyze(
    ticker: str = Query(..., description="e.g. AAPL or THYAO (with exchange=bist)"),
    period: str = Query("1y"),
    interval: str = Query("1d", description="e.g. 1d,1h,30m,5m"),
    headlines: Optional[str] = Query(None, description="Pipe-separated headlines"),
    exchange: str = Query("us", description="us (default) or bist (Istanbul .IS)"),
):
    """Full analysis pipeline → BUY/SELL/HOLD with breakdown."""
    ex = _parse_exchange(exchange)
    resolved = _resolve_ticker(ticker, ex)
    try:
        df = data_client.get_historical(resolved, period=period, interval=interval)
        enriched = tech_analyzer.run(df)
        iv = tech_analyzer.get_latest_signals(enriched)
        info = data_client.get_info(resolved)
        fundamental = fund_analyzer.analyze(info).to_dict()
        news = headlines.split("|") if headlines else [f"{resolved} stock analysis"]
        sentiment = sent_analyzer.analyze(news)
        out = signal_engine.final_signal(resolved, _sanitize(iv), _sanitize(sentiment), _sanitize(fundamental)).to_dict()
        out["timeframe"] = {"period": period, "interval": interval}
        out["mtf"] = _compute_mtf(resolved)
        out["prediction"] = _predict_next_move(_sanitize(iv), float(out.get("score", 0.0)), period, interval)
        out["risk_constraints"] = {
            "max_single_position_pct": 20,
            "max_sector_exposure_pct": 35,
            "max_correlated_cluster_pct": 45,
        }
        out["trade_guards"] = _trade_guards(resolved)
        try:
            cr = float(iv.get("close"))
        except (TypeError, ValueError):
            cr = None
        out["stress_scenarios"] = _build_stress_scenarios(cr) if cr and math.isfinite(cr) and cr > 0 else None
        ic = info.get("currency") if isinstance(info.get("currency"), str) else None
        if not ic:
            ic = "TRY" if resolved.endswith(".IS") else "USD"
        else:
            ic = ic.upper()
        rate = data_client.get_usd_try_rate()
        out["listing"] = {"exchange": ex, "input": ticker.strip().upper(), "resolved": resolved}
        out["instrument_currency"] = ic
        out["usd_try"] = round(float(rate), 8) if rate else None
        return _sanitize(out)
    except ValueError as e: raise HTTPException(404, str(e))
    except Exception as e:
        logger.error(traceback.format_exc()); raise HTTPException(500, str(e))


@app.post("/analyze/batch")
def analyze_batch(req: BatchRequest):
    """Batch analysis for multiple tickers."""
    results = []
    sent = sent_analyzer.analyze(req.headlines or ["market analysis"])
    for ticker in req.tickers:
        ticker = ticker.upper()
        try:
            df = data_client.get_historical(ticker)
            iv = _sanitize(tech_analyzer.get_latest_signals(tech_analyzer.run(df)))
            info = data_client.get_info(ticker)
            fundamental = _sanitize(fund_analyzer.analyze(info).to_dict())
            results.append(_sanitize(signal_engine.final_signal(ticker, iv, _sanitize(sent), fundamental).to_dict()))
        except Exception as e: results.append({"ticker": ticker, "error": str(e)})
    return {"results": results, "count": len(results)}


@app.get("/backtest")
def backtest(
    ticker: str = Query(...),
    period: str = Query("2y"),
    sentiment_score: float = Query(0.0),
    exchange: str = Query("us"),
):
    """Backtest using commission and slippage from config.yaml only."""
    t = _resolve_ticker(ticker, exchange)
    try:
        df = data_client.get_historical(t, period=period)
        return _sanitize(backtester.run(df, t, sentiment_score=sentiment_score).summary())
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/quote")
def live_quote(
    ticker: str = Query(..., description="Symbol for last traded price vs prior close"),
    exchange: str = Query("us"),
):
    """Lightweight quote for the UI price strip; safe to poll every few seconds."""
    try:
        t = _resolve_ticker(ticker, exchange)
        return _sanitize(data_client.get_live_quote(t))
    except ValueError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        logger.warning("quote %s: %s", ticker, e)
        raise HTTPException(502, str(e))


@app.get("/fx/usdtry")
def fx_usd_try():
    """Spot USD/TRY (TRY per 1 USD) for display conversion; same source as quotes."""
    try:
        r = data_client.get_usd_try_rate()
        if not r or r <= 0:
            raise HTTPException(502, "USD/TRY unavailable")
        return {"pair": "USDTRY=X", "usd_try": round(float(r), 8)}
    except HTTPException:
        raise
    except Exception as e:
        logger.warning("fx usdtry: %s", e)
        raise HTTPException(502, str(e))


@app.get("/info")
def info(ticker: str = Query(...), exchange: str = Query("us")):
    """Fundamental company data."""
    t = _resolve_ticker(ticker, exchange)
    try: return data_client.get_info(t)
    except Exception as e: raise HTTPException(500, str(e))


@app.get("/news")
def news(
    ticker: str = Query(...),
    limit: int = Query(5, ge=1, le=10),
    exchange: str = Query("us"),
):
    """Latest ticker news for Run Analysis panel."""
    try:
        t = _resolve_ticker(ticker, exchange)
        items = data_client.get_news(t, limit=limit)
        return {"ticker": t, "count": len(items), "items": items}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/announcements")
def announcements(
    ticker: str = Query(...),
    limit: int = Query(6, ge=1, le=12),
    exchange: str = Query("us"),
):
    """Important and expected institutional announcements impacting the stock."""
    try:
        t = _resolve_ticker(ticker, exchange)
        items = data_client.get_announcements(t, limit=limit)
        return {"ticker": t, "count": len(items), "items": items}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/walkforward")
def walkforward(
    ticker: str = Query(...),
    period: str = Query("5y"),
    train_bars: int = Query(252, ge=100),
    test_bars: int = Query(63, ge=20),
    exchange: str = Query("us"),
):
    """Walk-forward validation to reduce overfitting risk."""
    t = _resolve_ticker(ticker, exchange)
    try:
        df = data_client.get_historical(t, period=period, interval="1d")
        return backtester.run_walk_forward(df, t, train_bars=train_bars, test_bars=test_bars, sentiment_score=0.0)
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/portfolio/risk")
def portfolio_risk(req: BatchRequest):
    """Portfolio risk constraints + correlation limit suggestions."""
    ticks = [t.upper() for t in req.tickers][:15]
    if len(ticks) < 2:
        raise HTTPException(400, "Need at least 2 tickers for correlation analysis.")
    prices = {}
    for t in ticks:
        try:
            df = data_client.get_historical(t, period="1y", interval="1d")
            prices[t] = df["close"]
        except Exception:
            pass
    if len(prices) < 2:
        raise HTTPException(400, "Insufficient price series.")
    px = pd.DataFrame(prices).dropna()
    rets = px.pct_change().dropna()
    corr = rets.corr()
    avg_corr = corr.where(~np.eye(corr.shape[0], dtype=bool)).mean().mean()
    raw_w = {}
    for t in corr.columns:
        c = corr[t].drop(t).mean()
        raw_w[t] = 1.0 / (1.0 + max(0.0, float(c)))
    s = sum(raw_w.values())
    weights = {k: round(v / s, 4) for k, v in raw_w.items()} if s > 0 else {}
    return {
        "tickers_used": list(corr.columns),
        "avg_correlation": round(float(avg_corr), 4) if pd.notna(avg_corr) else None,
        "correlation_matrix": corr.round(3).to_dict(),
        "suggested_weights": weights,
        "constraints": {
            "max_single_position_pct": 0.20,
            "max_sector_exposure_pct": 0.35,
            "max_pair_correlation": 0.80,
        },
    }


@app.get("/calibration/drift")
def calibration_drift(
    ticker: str = Query(...),
    period: str = Query("2y"),
    exchange: str = Query("us"),
):
    """Probability calibration + simple live drift monitor."""
    t = _resolve_ticker(ticker, exchange)
    try:
        df = data_client.get_historical(t, period=period, interval="1d")
        if len(df) < 120:
            raise ValueError("Need more history for calibration/drift.")
        scores, outcomes = [], []
        for i in range(80, len(df) - 1):
            sl = df.iloc[:i+1].copy()
            iv = _sanitize(tech_analyzer.get_latest_signals(tech_analyzer.run(sl)))
            sig = signal_engine.final_signal(t, iv, {"score": 0.0, "label": "neutral"}, {"score": 0.0, "label": "neutral"}).to_dict()
            nxt_ret = (float(df.iloc[i+1]["close"]) - float(df.iloc[i]["close"])) / max(1e-9, float(df.iloc[i]["close"]))
            scores.append(float(sig.get("score", 0.0)))
            outcomes.append(1 if nxt_ret >= 0 else 0)
        diag = _compute_calibration_and_drift(scores, outcomes)
        return {"ticker": t, "samples": len(scores), "diagnostics": diag}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/readiness")
def investment_readiness(
    ticker: str = Query(..., description="Primary symbol"),
    peers: Optional[str] = Query(
        None,
        description="Optional comma-separated tickers for correlation context (e.g. MSFT,NVDA). If omitted, uses SPY.",
    ),
    exchange: str = Query("us"),
):
    """
    Unified Investment Readiness Score (0-100) from walk-forward validation,
    calibration/drift, and average pairwise correlation (diversification hygiene).
    """
    try:
        t = _resolve_ticker(ticker, exchange)
        pr = _resolve_peers_csv(peers, exchange)
        return compute_investment_readiness(t, peers=pr)
    except Exception as e:
        logger.error(traceback.format_exc())
        raise HTTPException(500, str(e))


@app.post("/journal")
def journal_create(req: JournalEntryRequest):
    """Append a trade / research snapshot for attribution (local JSONL file)."""
    t = req.ticker.strip().upper()
    if not t:
        raise HTTPException(400, "ticker required")
    payload = req.model_dump(exclude_none=True)
    payload["ticker"] = t
    return append_entry(payload)


@app.get("/journal")
def journal_list(
    ticker: Optional[str] = Query(None),
    limit: int = Query(40, ge=1, le=200),
):
    return {"count": limit, "items": read_entries(limit=limit, ticker=ticker)}


@app.patch("/journal/outcome")
def journal_outcome(req: JournalOutcomeRequest):
    ok = update_entry_outcome(req.entry_id, req.outcome_note, req.realized_pnl_usd)
    if not ok:
        raise HTTPException(404, "Journal entry not found.")
    return {"status": "ok", "id": req.entry_id}


@app.get("/scenario/stress")
def scenario_stress(
    ticker: str = Query(...),
    reference_price: Optional[float] = Query(
        None,
        description="Mark price; default last daily close.",
    ),
    shares: float = Query(0.0, description="Position size for PnL column (0 = price only)."),
    shocks: str = Query(
        "-15,-10,-5,-2,0,2,5,10,15",
        description="Comma-separated percent shocks to reference price.",
    ),
    exchange: str = Query("us"),
):
    """
    Simple linear P&amp;L scenarios (educational). Does not model options convexity or gap risk.
    """
    t = _resolve_ticker(ticker, exchange)
    try:
        df = data_client.get_historical(t, period="1mo", interval="1d")
        close = float(df["close"].iloc[-1]) if len(df) else None
    except Exception:
        close = None
    px = float(reference_price) if reference_price is not None else close
    if px is None or not math.isfinite(px) or px <= 0:
        raise HTTPException(400, "Need valid reference_price or fetchable history.")
    try:
        shock_list = [float(x.strip()) for x in shocks.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(400, "Invalid shocks list.")
    rows = []
    for s in shock_list:
        new_px = px * (1.0 + s / 100.0)
        row = {
            "shock_pct": round(s, 4),
            "price": round(new_px, 4),
            "pnl_usd": round((new_px - px) * shares, 2) if shares else None,
        }
        rows.append(row)
    return _sanitize(
        {
            "ticker": t,
            "reference_price": round(px, 4),
            "shares": shares,
            "rows": rows,
            "disclaimer": "Linear mark-to-market only; gaps, borrow, and liquidity not modeled.",
        }
    )


@app.get("/history")
def history(
    ticker: str = Query(...),
    period: str = Query("1y"),
    interval: str = Query("1d"),
    exchange: str = Query("us"),
):
    """OHLCV history for chart rendering."""
    t = _resolve_ticker(ticker, exchange)
    try:
        df = data_client.get_historical(t, period=period, interval=interval)
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("Unexpected index type for history data.")
        records = []
        for idx, row in df.iterrows():
            records.append({
                "time": idx.isoformat(),
                "open": _safe_num(float(row.get("open", 0.0))),
                "high": _safe_num(float(row.get("high", 0.0))),
                "low": _safe_num(float(row.get("low", 0.0))),
                "close": _safe_num(float(row.get("close", 0.0))),
                "volume": _safe_num(float(row.get("volume", 0.0))),
            })
        return {"ticker": t, "period": period, "interval": interval, "count": len(records), "series": records}
    except ValueError as e:
        raise HTTPException(404, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))
