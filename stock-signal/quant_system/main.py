"""
main.py — CLI Entry Point.

python main.py --ticker AAPL
python main.py --ticker NVDA --headlines "Earnings beat|AI demand up"
python main.py --ticker MSFT --backtest --period 2y
python main.py --tickers AAPL MSFT NVDA GOOGL --compare
python main.py --serve
Open UI: http://localhost:8000/ui
"""

import argparse, json, sys
import os
from data import MarketDataClient
from indicators import TechnicalAnalyzer
from sentiment import SentimentAnalyzer
from fundamental import FundamentalAnalyzer
from strategy import SignalEngine
from backtest import Backtester
from logger import setup_logger

logger = setup_logger(__name__)


def run_analysis(ticker, headlines=None, period="1y", intraday=False, run_backtest=False, verbose=True):
    dc = MarketDataClient(); ta = TechnicalAnalyzer(); sa = SentimentAnalyzer(); fa = FundamentalAnalyzer(); se = SignalEngine()
    ticker = ticker.upper()
    df = dc.get_intraday(ticker) if intraday else dc.get_historical(ticker, period=period)
    iv = ta.get_latest_signals(ta.run(df))
    sent = sa.analyze(headlines or [f"{ticker} stock analysis"])
    fundamental = fa.analyze(dc.get_info(ticker)).to_dict()
    result = se.final_signal(ticker, iv, sent, fundamental)
    if verbose: _print(result)
    out = {"signal_result": result.to_dict()}
    if run_backtest:
        bt = Backtester()
        r = bt.run(dc.get_historical(ticker, period="2y"), ticker, sentiment_score=sent["score"])
        r.print_summary(); out["backtest"] = r.summary()
    return out


def run_comparison(tickers, headlines=None, period="1y"):
    dc = MarketDataClient(); ta = TechnicalAnalyzer(); sa = SentimentAnalyzer(); fa = FundamentalAnalyzer(); se = SignalEngine()
    sent = sa.analyze(headlines or ["market analysis"])
    results = []
    for t in tickers:
        try:
            iv = ta.get_latest_signals(ta.run(dc.get_historical(t.upper(), period=period)))
            fundamental = fa.analyze(dc.get_info(t.upper())).to_dict()
            results.append(se.final_signal(t.upper(), iv, sent, fundamental))
        except Exception as e: logger.error(f"Failed {t}: {e}")
    results.sort(key=lambda r: r.score, reverse=True)
    print("\n" + "=" * 65 + "\n  TICKER COMPARISON RANKING\n" + "=" * 65)
    print(f"  {'RANK':<6} {'TICKER':<8} {'SIGNAL':<8} {'SCORE':>8} {'CONFIDENCE':<12}\n" + "-" * 65)
    for i, r in enumerate(results, 1):
        print(f"  {i:<6} {r.ticker:<8} {r.signal.value:<8} {r.score:>8.4f} {r.confidence:<12}")
    print("=" * 65 + "\n")


def _print(result):
    d = result.to_dict(); iv = d["indicator_values"]; cs = d["component_scores"]
    print("\n" + "═"*60 + f"\n  SIGMA — {d['ticker']}\n" + "═"*60)
    print(f"  {'SIGNAL':<28} {d['signal']}")
    print(f"  {'Score':<28} {d['score']:+.4f}")
    print(f"  {'Confidence':<28} {d['confidence']}")
    print("\n  ── Indicators ──")
    print(f"  {'Close':<28} ${iv.get('close',0):.2f}")
    if iv.get("rsi"): print(f"  {'RSI(14)':<28} {iv['rsi']:.2f}")
    if iv.get("macd_line"): print(f"  {'MACD Line':<28} {iv['macd_line']:.4f}")
    if iv.get("bb_pct"): print(f"  {'BB %':<28} {iv['bb_pct']:.3f}")
    if iv.get("stoch_k"): print(f"  {'Stochastic %K':<28} {iv['stoch_k']:.2f}")
    print("\n  ── Component Scores ──")
    for k, v in cs.items():
        print(f"  {'  '+k:<28} {'+' if v>=0 else '-'}{abs(v):.3f}  {'▓'*int(abs(v)*10)}")
    print(f"\n  ── Sentiment: {d['sentiment'].get('label','N/A')} ({d['sentiment'].get('score',0):+.4f}) ──")
    print("\n  ── Notes ──")
    for n in d.get("notes", []): print(f"  • {n}")
    print("═"*60 + "\n")


def main():
    p = argparse.ArgumentParser(description="SIGMA — AI stock analysis")
    p.add_argument("--ticker"); p.add_argument("--tickers", nargs="+")
    p.add_argument("--headlines"); p.add_argument("--period", default="1y")
    p.add_argument("--backtest", action="store_true"); p.add_argument("--intraday", action="store_true")
    p.add_argument("--compare", action="store_true"); p.add_argument("--serve", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    if args.serve:
        import uvicorn, yaml
        base_dir = os.path.dirname(__file__)
        with open(os.path.join(base_dir, "config.yaml")) as f: cfg = yaml.safe_load(f)
        a = cfg.get("api", {})
        uvicorn.run("api:app", host=a.get("host","0.0.0.0"), port=a.get("port",8000), reload=a.get("reload",False), app_dir=base_dir)
        return

    hl = args.headlines.split("|") if args.headlines else None
    if args.compare and args.tickers: run_comparison(args.tickers, hl, args.period); return

    tickers = args.tickers or ([args.ticker] if args.ticker else None)
    if not tickers: print("Error: provide --ticker or --tickers"); sys.exit(1)

    for t in tickers:
        out = run_analysis(t, hl, args.period, args.intraday, args.backtest, not args.json)
        if args.json: print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
