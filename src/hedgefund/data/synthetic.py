"""Deterministic synthetic market generator.

Used for tests, CI, and offline development so nothing depends on a vendor
being reachable. The process is a regime-switching market factor plus a
persistent latent per-name signal, which means the data has *some* genuine
structure for a model to find - unlike pure noise, where any backtest edge is
by definition a bug.

It is simulated data. Results on it say the plumbing works; they say nothing
about whether the strategy makes money on real markets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .base import validate_bars

# (annualised drift, annualised vol, persistence) per regime
_REGIMES = (
    (0.10, 0.12, 0.985),   # calm uptrend
    (-0.08, 0.22, 0.960),  # drawdown
    (0.02, 0.38, 0.930),   # stress
)
_TRANSITION = np.array(
    [
        [0.985, 0.010, 0.005],
        [0.030, 0.950, 0.020],
        [0.040, 0.060, 0.900],
    ]
)


@dataclass
class SyntheticProvider:
    """Generate reproducible OHLCV bars for an arbitrary symbol list."""

    seed: int = 7
    ann_factor: int = 252
    signal_strength: float = 0.12
    """Weight of the latent predictable component in each bar's return.

    Deliberately more generous than a real equity market so the pipeline is
    demonstrable end to end. Backtest numbers produced on this generator show
    that the machinery works; they are not a return forecast for anything.
    """

    def fetch(
        self, symbols: Iterable[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        symbols = list(symbols)
        index = pd.bdate_range(start=start, end=end, name="timestamp")
        if len(index) < 2:
            raise ValueError(f"date range {start}..{end} yields fewer than 2 bars")

        rng = np.random.default_rng(self.seed)
        n_bars, n_symbols = len(index), len(symbols)

        regimes = self._simulate_regimes(rng, n_bars)
        drift = np.array([_REGIMES[r][0] for r in regimes]) / self.ann_factor
        vol = np.array([_REGIMES[r][1] for r in regimes]) / np.sqrt(self.ann_factor)

        market = drift + vol * rng.standard_normal(n_bars)
        betas = rng.uniform(0.6, 1.4, size=n_symbols)
        idio_vol = rng.uniform(0.10, 0.28, size=n_symbols) / np.sqrt(self.ann_factor)

        # Latent AR(1) signal: drives tomorrow's return, so momentum-style
        # features carry real (weak) information about it.
        phi = rng.uniform(0.90, 0.97, size=n_symbols)
        theta = np.zeros((n_bars, n_symbols))
        shocks = rng.standard_normal((n_bars, n_symbols))
        for t in range(1, n_bars):
            theta[t] = phi * theta[t - 1] + np.sqrt(1 - phi**2) * shocks[t]

        idio = idio_vol * rng.standard_normal((n_bars, n_symbols))
        signal = self.signal_strength * idio_vol * np.vstack(
            [np.zeros(n_symbols), theta[:-1]]
        )
        returns = market[:, None] * betas[None, :] + idio + signal

        start_prices = rng.uniform(20.0, 300.0, size=n_symbols)
        closes = start_prices * np.exp(np.cumsum(returns, axis=0))

        out: dict[str, pd.DataFrame] = {}
        for j, symbol in enumerate(symbols):
            close = closes[:, j]
            prev_close = np.concatenate([[close[0]], close[:-1]])
            gap = 1.0 + 0.25 * idio_vol[j] * rng.standard_normal(n_bars)
            open_ = np.maximum(prev_close * gap, 0.01)

            span = np.abs(rng.standard_normal(n_bars)) * idio_vol[j] * close
            high = np.maximum(open_, close) + span * rng.uniform(0.2, 1.0, n_bars)
            low = np.minimum(open_, close) - span * rng.uniform(0.2, 1.0, n_bars)
            low = np.minimum(low, np.minimum(open_, close))
            low = np.maximum(low, 0.01)

            base_volume = rng.uniform(2e5, 5e6)
            activity = 1.0 + 3.0 * np.abs(returns[:, j]) / idio_vol[j]
            volume = np.round(
                base_volume * activity * np.exp(0.3 * rng.standard_normal(n_bars))
            )

            frame = pd.DataFrame(
                {
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                },
                index=index,
            )
            out[symbol] = validate_bars(frame, symbol)
        return out

    def _simulate_regimes(self, rng: np.random.Generator, n_bars: int) -> np.ndarray:
        states = np.zeros(n_bars, dtype=int)
        for t in range(1, n_bars):
            states[t] = rng.choice(len(_REGIMES), p=_TRANSITION[states[t - 1]])
        return states
