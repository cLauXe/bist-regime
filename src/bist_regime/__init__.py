"""bist-regime — BIST 100 (XU100) bull/bear/chop classifier.

Tiny, pure-pandas regime detection for Turkish equity strategies.
"""
from .regime import (
    DEFAULT,
    Regime,
    RegimeConfig,
    RegimeVerdict,
    detect_from_ohlc,
    strategy_weights,
)

__version__ = "0.1.0"
__all__ = [
    "Regime",
    "RegimeConfig",
    "RegimeVerdict",
    "DEFAULT",
    "detect_from_ohlc",
    "strategy_weights",
]
