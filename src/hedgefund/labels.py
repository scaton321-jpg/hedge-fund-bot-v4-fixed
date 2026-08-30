"""Forward-looking labels, and the bookkeeping that keeps them honest.

A label stamped at bar *t* is realised over ``(t, t + horizon]``. That means it
is *not knowable* until bar ``t + horizon``. :func:`build_labels` returns that
realisation time alongside the label, and the cross-validator in
:mod:`hedgefund.validation` uses it to purge training samples whose outcome
window overlaps the test window.

Forgetting this is the classic way a walk-forward backtest leaks: the split
looks chronological, but the last few training labels were only observable
inside the test period.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import LabelConfig
from .data.base import MarketData
from .features import SYMBOL_LEVEL, TIME_LEVEL, stack_panel


@dataclass(frozen=True)
class Labels:
    """Targets plus the timestamp at which each one became observable."""

    y: pd.Series
    """Forward return, indexed by (timestamp, symbol)."""

    known_at: pd.Series
    """For each row, the timestamp when the label was realised (t + horizon)."""

    horizon: int

    def __post_init__(self) -> None:
        if not self.y.index.equals(self.known_at.index):
            raise ValueError("y and known_at must share an index")

    def dropna(self) -> "Labels":
        mask = self.y.notna() & self.known_at.notna()
        return Labels(self.y[mask], self.known_at[mask], self.horizon)


def build_labels(md: MarketData, cfg: LabelConfig) -> Labels:
    close = md.close
    horizon = cfg.horizon

    forward = close.shift(-horizon) / close - 1.0

    if cfg.kind == "forward_return_vol_adj":
        # Scale by volatility known at t (backward-looking window), never by
        # the realised volatility of the forward window itself.
        realised_vol = (
            close.pct_change(fill_method=None)
            .rolling(21, min_periods=21)
            .std()
            .shift(1)
        )
        forward = forward / (realised_vol.replace(0.0, np.nan) * np.sqrt(horizon))
    elif cfg.kind != "forward_return":
        raise ValueError(f"unsupported label kind: {cfg.kind!r}")

    if cfg.winsorize > 0:
        lower = forward.quantile(cfg.winsorize, axis=1)
        upper = forward.quantile(1.0 - cfg.winsorize, axis=1)
        forward = forward.clip(lower=lower, upper=upper, axis=0)

    index = close.index
    known_at_per_row = pd.Series(
        index.to_series().shift(-horizon).to_numpy(), index=index, name="known_at"
    )
    known_at_panel = pd.DataFrame(
        np.repeat(known_at_per_row.to_numpy()[:, None], close.shape[1], axis=1),
        index=index,
        columns=close.columns,
    )

    y = stack_panel(forward).rename("y")
    known_at = stack_panel(known_at_panel).rename("known_at")
    for series in (y, known_at):
        series.index = series.index.set_names([TIME_LEVEL, SYMBOL_LEVEL])

    return Labels(y.sort_index(), known_at.sort_index(), horizon)
