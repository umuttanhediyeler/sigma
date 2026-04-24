"""
backtest.py — Walk-forward Backtesting Engine.
No lookahead bias. Commission + slippage modeled. Full performance metrics.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
import os
import yaml
from indicators import TechnicalAnalyzer
from strategy import SignalEngine, Signal
from logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class Trade:
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    shares: float = 0.0
    pnl: float = 0.0
    return_pct: float = 0.0
    signal: str = ""


@dataclass
class BacktestResult:
    ticker: str
    initial_capital: float
    final_capital: float
    total_return_pct: float
    annualized_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate_pct: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    avg_win_pct: float
    avg_loss_pct: float
    profit_factor: float
    equity_curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    trades: List[Trade] = field(default_factory=list)

    def summary(self):
        return {
            "ticker": self.ticker,
            "initial_capital": f"${self.initial_capital:,.2f}",
            "final_capital": f"${self.final_capital:,.2f}",
            "total_return": f"{self.total_return_pct:.2f}%",
            "annualized_return": f"{self.annualized_return_pct:.2f}%",
            "sharpe_ratio": f"{self.sharpe_ratio:.3f}",
            "max_drawdown": f"{self.max_drawdown_pct:.2f}%",
            "win_rate": f"{self.win_rate_pct:.1f}%",
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "avg_win": f"{self.avg_win_pct:.2f}%",
            "avg_loss": f"{self.avg_loss_pct:.2f}%",
            "profit_factor": f"{self.profit_factor:.2f}",
        }

    def print_summary(self):
        print("\n" + "=" * 55)
        print(f"  BACKTEST RESULTS — {self.ticker}")
        print("=" * 55)
        for k, v in self.summary().items(): print(f"  {k:<25} {v}")
        print("=" * 55 + "\n")


class Backtester:
    """
    Event-driven walk-forward backtester.
    Position sizing: 100% capital per trade. Slippage and commission on both sides.
    """

    def __init__(self, config_path="config.yaml"):
        if not os.path.isabs(config_path):
            config_path = os.path.join(os.path.dirname(__file__), config_path)
        with open(config_path) as f: cfg = yaml.safe_load(f)
        bt = cfg.get("backtest", {})
        self.initial_capital = bt.get("initial_capital", 100_000.0)
        self.commission = bt.get("commission", 0.001)
        self.slippage = bt.get("slippage", 0.0005)
        self.risk_free_rate = bt.get("risk_free_rate", 0.05)
        self.analyzer = TechnicalAnalyzer(config_path)
        self.engine = SignalEngine(config_path)
        self.warmup_bars = 60
        logger.info(f"Backtester initialized | capital=${self.initial_capital:,.0f}")

    def _slip(self, price, buying): return price * (1 + self.slippage) if buying else price * (1 - self.slippage)
    def _comm(self, value): return value * self.commission

    def run(
        self,
        df: pd.DataFrame,
        ticker: str,
        sentiment_score: float = 0.0,
        verbose: bool = False,
        commission: Optional[float] = None,
        slippage: Optional[float] = None,
    ) -> BacktestResult:
        """
        Simulate strategy on historical data bar-by-bar.

        Args:
            df: Raw OHLCV DataFrame (lowercase cols, DatetimeIndex).
            ticker: Symbol for reporting.
            sentiment_score: Fixed sentiment for all bars.
            verbose: Print each trade.

        Returns:
            BacktestResult with equity curve and full metrics.
        """
        if len(df) < self.warmup_bars + 10:
            raise ValueError(f"Need ≥{self.warmup_bars+10} bars. Got {len(df)}.")

        comm = self.commission if commission is None else float(commission)
        slip = self.slippage if slippage is None else float(slippage)

        def _slip_px(price, buying):
            return price * (1 + slip) if buying else price * (1 - slip)

        def _comm_px(value):
            return value * comm

        capital = self.initial_capital
        position: Optional[Trade] = None
        trades: List[Trade] = []
        equity_history = []
        sent_dict = {"score": sentiment_score, "label": "positive" if sentiment_score > 0.05 else ("negative" if sentiment_score < -0.05 else "neutral")}

        for i in range(self.warmup_bars, len(df)):
            date = df.index[i]
            close = df.iloc[i]["close"]
            try:
                enriched = self.analyzer.run(df.iloc[:i+1].copy())
                iv = self.analyzer.get_latest_signals(enriched)
            except Exception:
                equity_history.append({"date": date, "equity": capital + (position.shares * close if position else 0)}); continue

            sig = self.engine.final_signal(ticker, iv, sent_dict).signal

            if position is None and sig == Signal.BUY:
                ep = _slip_px(close, True)
                shares = (capital - _comm_px(capital)) / ep
                position = Trade(entry_date=date, entry_price=ep, shares=shares, signal="BUY")
                capital = 0.0
                if verbose: print(f"  BUY  {date.date()} @ ${ep:.2f}")

            elif position is not None and sig == Signal.SELL:
                xp = _slip_px(close, False)
                gross = position.shares * xp
                net = gross - _comm_px(gross)
                position.exit_date = date; position.exit_price = xp
                position.pnl = net - position.shares * position.entry_price
                position.return_pct = (xp - position.entry_price) / position.entry_price * 100
                capital = net
                if verbose: print(f"  SELL {date.date()} @ ${xp:.2f} | PnL=${position.pnl:.2f}")
                trades.append(position); position = None

            equity_history.append({"date": date, "equity": capital + (position.shares * close if position else 0)})

        if position is not None:
            lc = df.iloc[-1]["close"]; xp = _slip_px(lc, False)
            gross = position.shares * xp; net = gross - _comm_px(gross)
            position.exit_date = df.index[-1]; position.exit_price = xp
            position.pnl = net - position.shares * position.entry_price
            position.return_pct = (xp - position.entry_price) / position.entry_price * 100
            capital = net; trades.append(position)

        eq_df = pd.DataFrame(equity_history).set_index("date")
        final = capital
        total_ret = (final / self.initial_capital - 1) * 100
        ny = len(eq_df) / 252.0
        ann_ret = ((final / self.initial_capital) ** (1/ny) - 1) * 100 if ny > 0 else 0.0
        if len(eq_df) > 1:
            dr = eq_df["equity"].pct_change().dropna()
            ex = dr - self.risk_free_rate / 252
            sharpe = ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else 0.0
        else: sharpe = 0.0
        max_dd = ((eq_df["equity"] - eq_df["equity"].cummax()) / eq_df["equity"].cummax()).min() * 100
        wins = [t for t in trades if t.pnl > 0]; losses = [t for t in trades if t.pnl <= 0]
        wr = len(wins) / len(trades) * 100 if trades else 0.0
        gp = sum(t.pnl for t in wins); gl = abs(sum(t.pnl for t in losses))
        return BacktestResult(
            ticker=ticker, initial_capital=self.initial_capital, final_capital=final,
            total_return_pct=total_ret, annualized_return_pct=ann_ret, sharpe_ratio=sharpe,
            max_drawdown_pct=max_dd, win_rate_pct=wr, total_trades=len(trades),
            winning_trades=len(wins), losing_trades=len(losses),
            avg_win_pct=np.mean([t.return_pct for t in wins]) if wins else 0.0,
            avg_loss_pct=np.mean([t.return_pct for t in losses]) if losses else 0.0,
            profit_factor=(gp/gl) if gl > 0 else float("inf"),
            equity_curve=eq_df, trades=trades,
        )

    def run_walk_forward(self, df: pd.DataFrame, ticker: str, train_bars: int = 252, test_bars: int = 63, sentiment_score: float = 0.0):
        """
        Walk-forward validation: evaluate across rolling train/test windows.
        Returns fold-level results and aggregate stats.
        """
        if len(df) < (train_bars + test_bars + self.warmup_bars):
            raise ValueError("Insufficient data for walk-forward validation.")
        folds = []
        i = train_bars
        while i + test_bars <= len(df):
            test_slice = df.iloc[i - self.warmup_bars:i + test_bars].copy()
            try:
                r = self.run(test_slice, ticker, sentiment_score=sentiment_score, verbose=False)
                folds.append({
                    "start": str(df.index[i].date()),
                    "end": str(df.index[i + test_bars - 1].date()),
                    "total_return_pct": round(r.total_return_pct, 3),
                    "sharpe": round(r.sharpe_ratio, 3),
                    "max_drawdown_pct": round(r.max_drawdown_pct, 3),
                    "win_rate_pct": round(r.win_rate_pct, 2),
                    "trades": r.total_trades,
                })
            except Exception:
                pass
            i += test_bars
        if not folds:
            return {"ticker": ticker, "folds": [], "aggregate": {}}
        agg = {
            "avg_return_pct": round(float(np.mean([f["total_return_pct"] for f in folds])), 3),
            "avg_sharpe": round(float(np.mean([f["sharpe"] for f in folds])), 3),
            "avg_drawdown_pct": round(float(np.mean([f["max_drawdown_pct"] for f in folds])), 3),
            "avg_win_rate_pct": round(float(np.mean([f["win_rate_pct"] for f in folds])), 2),
            "fold_count": len(folds),
        }
        return {"ticker": ticker, "folds": folds, "aggregate": agg}
