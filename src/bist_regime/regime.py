"""BIST 100 (XU100) regime classifier — bull / bear / chop.

A tiny, dependency-light module for classifying the current regime of the
Istanbul stock exchange (or any single OHLC series). Pure pandas.

Logic:
  - 200-day moving average separates BULL from BEAR.
  - ATR / close, normalized by 30-day rolling mean, gauges chop.
  - If ATR ratio > chop_threshold (default 1.5x) → CHOP overrides trend.

Defaults are calibrated for BIST 100 daily bars; override with
RegimeConfig if you point this at another instrument or timeframe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd


Regime = Literal["BULL", "BEAR", "CHOP"]


@dataclass(frozen=True)
class RegimeConfig:
    """Tunable thresholds for regime detection.

    weights_* tuples are conventional 4-strategy weights ordered as
    (pairs, momentum, mean_revert, factor) — adapt them to whatever
    sleeves your portfolio has.
    """

    ma_window: int = 200
    atr_window: int = 14
    atr_norm_window: int = 30
    chop_threshold: float = 1.5  # atr_norm > 1.5x rolling mean → CHOP
    weights_bull: tuple[float, float, float, float] = (0.20, 0.35, 0.20, 0.25)
    weights_bear: tuple[float, float, float, float] = (0.20, 0.10, 0.30, 0.40)
    weights_chop: tuple[float, float, float, float] = (0.35, 0.10, 0.35, 0.20)
    weights_default: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)


DEFAULT = RegimeConfig()


@dataclass(frozen=True)
class RegimeVerdict:
    regime: Regime
    close: float
    ma200: float
    atr_norm: float
    atr_norm_mean: float
    chop_ratio: float


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    tr1 = (high - low).abs()
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def detect_from_ohlc(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    config: RegimeConfig = DEFAULT,
) -> RegimeVerdict | None:
    """Classify the regime of the last bar, given OHLC series.

    Returns ``None`` when there isn't enough history to compute the moving
    average and ATR baselines.
    """
    df = pd.concat([high.rename("h"), low.rename("l"), close.rename("c")], axis=1).dropna()
    if len(df) < max(config.ma_window, config.atr_norm_window):
        return None

    ma = df["c"].rolling(config.ma_window).mean()
    atr = _atr(df["h"], df["l"], df["c"], config.atr_window)
    atr_norm = (atr / df["c"]).fillna(0.0)
    atr_mean = atr_norm.rolling(config.atr_norm_window).mean()

    last_close = float(df["c"].iloc[-1])
    last_ma = float(ma.iloc[-1])
    last_atr_norm = float(atr_norm.iloc[-1])
    last_atr_mean = float(atr_mean.iloc[-1])
    chop_ratio = 0.0 if last_atr_mean == 0 else last_atr_norm / last_atr_mean

    if chop_ratio > config.chop_threshold:
        regime: Regime = "CHOP"
    elif last_close > last_ma:
        regime = "BULL"
    else:
        regime = "BEAR"

    return RegimeVerdict(
        regime=regime,
        close=last_close,
        ma200=last_ma,
        atr_norm=last_atr_norm,
        atr_norm_mean=last_atr_mean,
        chop_ratio=chop_ratio,
    )


def strategy_weights(regime: Regime | None, config: RegimeConfig = DEFAULT) -> dict[str, float]:
    """Map a regime label to (pairs, momentum, mean_revert, factor) weights."""
    if regime == "BULL":
        weights = config.weights_bull
    elif regime == "BEAR":
        weights = config.weights_bear
    elif regime == "CHOP":
        weights = config.weights_chop
    else:
        weights = config.weights_default
    return {
        "pairs": weights[0],
        "momentum": weights[1],
        "mean_revert": weights[2],
        "factor": weights[3],
    }
