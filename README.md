# bist-regime

Tiny BIST 100 regime classifier — **bull / bear / chop**, in pure pandas.

A 200-day moving average splits trend from counter-trend; an ATR-based
volatility ratio overrides that label with **CHOP** when the tape is
disorderly. Output is either a verdict object or a 4-sleeve weight
dictionary you can plug straight into a portfolio allocator.

```python
import yfinance as yf
from bist_regime import detect_from_ohlc, strategy_weights

df = yf.download("XU100.IS", period="2y", auto_adjust=True, progress=False)
verdict = detect_from_ohlc(df["High"], df["Low"], df["Close"])

print(verdict.regime)              # 'BULL' | 'BEAR' | 'CHOP'
print(strategy_weights(verdict.regime))
# {'pairs': 0.20, 'momentum': 0.35, 'mean_revert': 0.20, 'factor': 0.25}
```

## Why

Most retail BIST tooling either ignores regime entirely or hard-codes a
single moving-average crossover. That works in trending years and quietly
underperforms in chop. This module makes the regime explicit, separates
"trend up vs. trend down" from "stop trading the trend," and exposes the
thresholds so you can recalibrate as your timeframe changes.

## Install

```bash
pip install bist-regime
```

Requires Python 3.9+ and pandas. `yfinance` is optional, only used by the
example.

## Output

`detect_from_ohlc(high, low, close, config=DEFAULT)` returns either:

- `None` — not enough history (default needs 200+ bars), or
- `RegimeVerdict(regime, close, ma200, atr_norm, atr_norm_mean, chop_ratio)`.

Where:

| Field            | Meaning                                              |
| ---------------- | ---------------------------------------------------- |
| `regime`         | `"BULL"` / `"BEAR"` / `"CHOP"`                       |
| `close`          | Last close                                           |
| `ma200`          | 200-day moving average of close                      |
| `atr_norm`       | ATR(14) / close (volatility-as-fraction)             |
| `atr_norm_mean`  | 30-day rolling mean of `atr_norm`                    |
| `chop_ratio`     | `atr_norm / atr_norm_mean` — CHOP if > 1.5x          |

`strategy_weights(regime)` returns a dict suitable for a 4-sleeve
ensemble (pairs, momentum, mean_revert, factor). The defaults are a
starting point — override with `RegimeConfig(weights_bull=...)` etc.

## Configuration

```python
from bist_regime import RegimeConfig, detect_from_ohlc

cfg = RegimeConfig(
    ma_window=150,            # shorter trend filter
    atr_window=10,
    chop_threshold=1.3,       # be more sensitive to vol spikes
    weights_bull=(0.10, 0.50, 0.10, 0.30),
)
detect_from_ohlc(h, l, c, cfg)
```

## What this is not

- Not a backtest framework, not a strategy, not a forecaster.
- Not investment advice.
- Not a substitute for actually understanding why your portfolio
  underperformed — it's a label, that's it.

## License

MIT — do whatever, just don't pretend you wrote it.
