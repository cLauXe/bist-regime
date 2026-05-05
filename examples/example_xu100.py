"""Example: detect today's BIST 100 regime using yfinance.

Run:
    pip install bist-regime yfinance
    python example_xu100.py
"""
from __future__ import annotations

import sys

try:
    import yfinance as yf
except ImportError:
    print("yfinance not installed. Run: pip install yfinance", file=sys.stderr)
    sys.exit(1)

import pandas as pd

from bist_regime import detect_from_ohlc, strategy_weights


def main() -> int:
    print("Fetching XU100 (BIST 100) daily bars from Yahoo Finance...")
    df = yf.download("XU100.IS", period="2y", interval="1d", progress=False, auto_adjust=True)
    if df.empty:
        print("No data returned for XU100.IS", file=sys.stderr)
        return 1

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    verdict = detect_from_ohlc(df["High"], df["Low"], df["Close"])
    if verdict is None:
        print("Not enough history to classify (need >= 200 days)", file=sys.stderr)
        return 1

    print(f"\nBIST 100 — {df.index[-1].date()}")
    print(f"  Close      : {verdict.close:.2f}")
    print(f"  200d MA    : {verdict.ma200:.2f}")
    print(f"  ATR/close  : {verdict.atr_norm:.4f}")
    print(f"  Chop ratio : {verdict.chop_ratio:.2f}x")
    print(f"  Regime     : {verdict.regime}")

    weights = strategy_weights(verdict.regime)
    print(f"\nSuggested 4-sleeve weights:")
    for name, w in weights.items():
        print(f"  {name:12s} {w * 100:5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
