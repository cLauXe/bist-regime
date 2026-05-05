"""Smoke tests for bist_regime."""
import math

import numpy as np
import pandas as pd
import pytest

from bist_regime import detect_from_ohlc, strategy_weights, RegimeConfig


def _synthetic_ohlc(n: int, drift: float, volatility: float, seed: int = 42) -> tuple[pd.Series, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, volatility, n)
    close = pd.Series(100.0 * np.exp(np.cumsum(rets)), name="close")
    high = close * (1.0 + rng.uniform(0.0, 0.005, n))
    low = close * (1.0 - rng.uniform(0.0, 0.005, n))
    return high, low, close


def test_returns_none_on_short_series():
    high, low, close = _synthetic_ohlc(50, 0.001, 0.01)
    assert detect_from_ohlc(high, low, close) is None


def test_bull_when_uptrend_low_vol():
    high, low, close = _synthetic_ohlc(400, drift=0.001, volatility=0.005)
    verdict = detect_from_ohlc(high, low, close)
    assert verdict is not None
    assert verdict.regime in {"BULL", "CHOP"}  # mostly BULL, some seeds chop
    assert verdict.close > 0


def test_bear_when_downtrend():
    high, low, close = _synthetic_ohlc(400, drift=-0.001, volatility=0.005)
    verdict = detect_from_ohlc(high, low, close)
    assert verdict is not None
    assert verdict.regime in {"BEAR", "CHOP"}


def test_strategy_weights_sum_to_one():
    for regime in ("BULL", "BEAR", "CHOP", None):
        weights = strategy_weights(regime)
        total = sum(weights.values())
        assert math.isclose(total, 1.0, abs_tol=1e-9), f"{regime}: sum={total}"


def test_custom_config_thresholds():
    cfg = RegimeConfig(ma_window=50, atr_window=7, atr_norm_window=15)
    high, low, close = _synthetic_ohlc(200, drift=0.0005, volatility=0.008)
    verdict = detect_from_ohlc(high, low, close, cfg)
    assert verdict is not None
    assert verdict.regime in {"BULL", "BEAR", "CHOP"}
