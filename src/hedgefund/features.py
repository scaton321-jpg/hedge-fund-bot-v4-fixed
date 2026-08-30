"""Point-in-time feature construction.

The one rule this module exists to enforce:

    the feature row stamped at bar *t* may only contain information that was
    observable at the close of bar *t - lag*.

Every raw panel is built with backward-looking pandas operations (rolling,
pct_change, ewm) and then passed through a *single* shift at the end of
:func:`build_features`. Having exactly one place where the shift happens is
deliberate - it is the difference between a rule you can audit and a rule you
hope forty scattered expressions all got right.

``tests/test_leakage.py`` verifies the guarantee empirically by rebuilding the
features on truncated history and checking the rows do not move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FeatureConfig
from .data.base import MarketData
from .errors import LeakageError
from .logging_utils import get_logger

log = get_logger(__name__)

TIME_LEVEL = "timestamp"
SYMBOL_LEVEL = "symbol"


def stack_panel(panel: pd.DataFrame) -> pd.Series:
    """Stack a (timestamp x symbol) panel to a long Series, keeping NaN rows.

    pandas changed both the default and the opt-in keyword for this between
    2.x and 3.x; NaN rows must survive so features and labels stay index-aligned.
    """
    try:
        return panel.stack(future_stack=True)
    except TypeError:  # pandas < 2.1
        return panel.stack(dropna=False)


def _rsi(close: pd.DataFrame, window: int) -> pd.DataFrame:
    """Wilder's RSI, rescaled to [-1, 1] so it sits on the same scale as the rest."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(avg_loss.notna() & avg_gain.notna())
    return rsi / 50.0 - 1.0


def _zscore(frame: pd.DataFrame, window: int) -> pd.DataFrame:
    mean = frame.rolling(window, min_periods=window).mean()
    std = frame.rolling(window, min_periods=window).std()
    return (frame - mean) / std.replace(0.0, np.nan)


def raw_feature_panels(md: MarketData, cfg: FeatureConfig) -> dict[str, pd.DataFrame]:
    """Build unlagged (timestamp x symbol) panels.

    These are *not* safe to use directly: a value at bar *t* includes bar *t*.
    :func:`build_features` applies the lag. Exposed separately so tests can
    check the lag is what actually creates the safety margin.
    """
    close = md.close
    volume = md.field("volume")
    returns = close.pct_change(fill_method=None)

    panels: dict[str, pd.DataFrame] = {}

    for window in cfg.momentum_windows:
        panels[f"mom_{window}"] = close.pct_change(window, fill_method=None)

    vol = returns.rolling(cfg.vol_window, min_periods=cfg.vol_window).std()
    panels["vol"] = vol
    # Momentum scaled by risk: the same 10% move means different things in a
    # 12-vol name and a 60-vol name.
    longest = max(cfg.momentum_windows)
    panels["mom_risk_adj"] = close.pct_change(longest, fill_method=None) / vol.replace(
        0.0, np.nan
    )

    panels["rsi"] = _rsi(close, cfg.rsi_window)
    panels["reversal"] = -_zscore(close, cfg.mean_reversion_window)
    panels["volume_z"] = _zscore(volume, cfg.volume_window)
    panels["range"] = (
        (md.field("high") - md.field("low")) / close.replace(0.0, np.nan)
    ).rolling(cfg.vol_window, min_periods=cfg.vol_window).mean()

    return panels


def build_features(md: MarketData, cfg: FeatureConfig) -> pd.DataFrame:
    """Return a lagged, leakage-safe feature matrix.

    Index is a (timestamp, symbol) MultiIndex; columns are feature names.
    """
    if cfg.lag < 1:
        raise LeakageError("features.lag must be >= 1; see FeatureConfig.lag")

    panels = raw_feature_panels(md, cfg)

    # ---- the single point-in-time boundary in the whole codebase ----
    lagged = {name: panel.shift(cfg.lag) for name, panel in panels.items()}

    if cfg.cross_sectional_rank:
        # Ranking happens *after* the shift, across symbols within one
        # timestamp, so it still only ever sees already-lagged values.
        lagged = {name: _cross_sectional_rank(panel) for name, panel in lagged.items()}

    stacked = {
        name: stack_panel(panel).rename(name) for name, panel in lagged.items()
    }
    features = pd.concat(stacked.values(), axis=1)
    features.index = features.index.set_names([TIME_LEVEL, SYMBOL_LEVEL])
    features = features.replace([np.inf, -np.inf], np.nan).sort_index()

    log.info(
        "built features",
        extra={
            "rows": int(len(features)),
            "columns": int(features.shape[1]),
            "lag": cfg.lag,
        },
    )
    return features


def _cross_sectional_rank(panel: pd.DataFrame) -> pd.DataFrame:
    """Rank across symbols within each timestamp, mapped to [-0.5, 0.5].

    Ranking makes the model robust to regime shifts in feature scale, and
    caps the influence of a single blown-out observation.
    """
    counts = panel.notna().sum(axis=1)
    ranks = panel.rank(axis=1, method="average", na_option="keep")
    normalised = ranks.sub(0.5, axis=0).div(counts.replace(0, np.nan), axis=0) - 0.5

    # A row with fewer than two observations carries no cross-sectional
    # information, so it ranks flat rather than arbitrarily. Broadcast the row
    # mask explicitly: `DataFrame.where` with a Series condition aligns on
    # columns, not the index, which silently corrupts cells.
    degenerate = pd.DataFrame(
        np.repeat(counts.le(1).to_numpy()[:, None], panel.shape[1], axis=1),
        index=panel.index,
        columns=panel.columns,
    )
    observed = panel.notna()
    return normalised.where(observed).mask(degenerate & observed, 0.0)


def feature_columns(features: pd.DataFrame) -> list[str]:
    return list(features.columns)
