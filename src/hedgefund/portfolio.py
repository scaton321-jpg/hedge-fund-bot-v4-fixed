"""Turn alpha predictions into target portfolio weights.

The model says which names look good. This module decides how much to own,
which is where most of the realised risk actually comes from. Constraints are
applied in a fixed order and the result is asserted at the end, so a bug here
surfaces as an exception rather than as a 3x-levered position.

Order of operations:

1. cross-sectional score  -> raw weights (dollar-neutral if long/short)
2. per-name cap           -> no single position dominates
3. net-exposure cap       -> control directional market risk
4. volatility targeting   -> scale gross so ex-ante vol hits the target
5. gross cap              -> hard ceiling that overrides the vol scaler
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PortfolioConfig
from .logging_utils import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class PortfolioConstructor:
    cfg: PortfolioConfig
    trading_days_per_year: int = 252

    def target_weights(
        self,
        scores: pd.Series,
        returns_window: pd.DataFrame | None = None,
    ) -> pd.Series:
        """Map cross-sectional scores to target weights.

        ``scores`` is indexed by symbol (NaN allowed - those names get zero).
        ``returns_window`` is a (time x symbol) frame of *past* returns used to
        estimate risk; pass ``None`` to skip volatility targeting.
        """
        cfg = self.cfg
        clean = scores.astype("float64").replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if clean.abs().sum() == 0.0:
            return clean * 0.0

        weights = self._score_to_weights(clean)
        weights = self._cap_per_name(weights)
        weights = self._cap_net(weights)

        scale = self._vol_scale(weights, returns_window)
        weights = weights * scale

        gross = weights.abs().sum()
        if gross > cfg.max_gross:
            weights = weights * (cfg.max_gross / gross)

        # Volatility targeting can scale the book *up*, so the per-name and net
        # caps are re-applied afterwards rather than trusted from before it.
        weights = self._cap_per_name(weights, renormalise=False)
        weights = self._cap_net(weights)
        self._assert_within_limits(weights)
        return weights

    # -- steps ------------------------------------------------------------
    def _score_to_weights(self, scores: pd.Series) -> pd.Series:
        if self.cfg.long_short:
            # Demean so the book is roughly market-neutral before the net cap.
            centred = scores - scores.mean()
        else:
            centred = scores.clip(lower=0.0)
        gross = centred.abs().sum()
        if gross == 0.0:
            return centred * 0.0
        return centred / gross

    def _cap_per_name(self, weights: pd.Series, *, renormalise: bool = True) -> pd.Series:
        capped = weights.clip(-self.cfg.max_weight, self.cfg.max_weight)
        if not renormalise:
            return capped
        gross = capped.abs().sum()
        if gross == 0.0:
            return capped
        rescaled = capped / gross
        # Rescaling can push a name back over the cap; a few passes converge.
        for _ in range(8):
            if (rescaled.abs() <= self.cfg.max_weight + 1e-12).all():
                break
            rescaled = rescaled.clip(-self.cfg.max_weight, self.cfg.max_weight)
            gross = rescaled.abs().sum()
            if gross == 0.0:
                break
            rescaled = rescaled / gross
        return rescaled

    def _cap_net(self, weights: pd.Series) -> pd.Series:
        """Shift the book toward the net-exposure limit without reordering it.

        A single uniform shift is not enough: names already sitting at the
        per-name cap get clipped straight back, silently undoing part of the
        adjustment. So the shift is spread only across names that still have
        room to move, and repeated until the limit is met.
        """
        limit = self.cfg.max_net
        cap = self.cfg.max_weight
        tol = 1e-12
        net_before = float(weights.sum())
        adjusted = weights.copy()

        for _ in range(16):
            net = float(adjusted.sum())
            if abs(net) <= limit + tol:
                break
            excess = net - np.sign(net) * limit
            movable = adjusted > -cap + tol if excess > 0 else adjusted < cap - tol
            n_movable = int(movable.sum())
            if n_movable == 0:
                break
            adjusted[movable] = (adjusted[movable] - excess / n_movable).clip(-cap, cap)
        else:  # pragma: no cover - convergence guard
            log.warning("net-exposure adjustment did not converge; scaling instead")

        # If every name is pinned at its cap there is no shift left to make, so
        # shrink the whole book. Scaling moves net and gross together, which
        # always satisfies the limit.
        net = float(adjusted.sum())
        if abs(net) > limit + tol:
            adjusted = adjusted * (limit / abs(net))

        if abs(net_before) > limit + tol:
            log.debug(
                "net exposure capped",
                extra={
                    "net_before": round(net_before, 4),
                    "net_after": round(float(adjusted.sum()), 4),
                },
            )
        return adjusted

    def _vol_scale(self, weights: pd.Series, returns_window: pd.DataFrame | None) -> float:
        if returns_window is None or returns_window.empty:
            return 1.0
        window = returns_window.tail(self.cfg.vol_lookback)
        if len(window) < max(5, self.cfg.vol_lookback // 4):
            log.debug("insufficient history for vol targeting; no scaling applied")
            return 1.0

        aligned = window.reindex(columns=weights.index).astype("float64")
        portfolio_returns = aligned.mul(weights, axis=1).sum(axis=1, min_count=1).dropna()
        if len(portfolio_returns) < 5:
            return 1.0

        realised = float(portfolio_returns.std()) * np.sqrt(self.trading_days_per_year)
        realised = max(realised, self.cfg.vol_floor)
        scale = self.cfg.target_vol / realised
        # Never lever up more than the gross cap will allow anyway.
        max_scale = self.cfg.max_gross / max(float(weights.abs().sum()), 1e-12)
        return float(min(scale, max_scale))

    def _assert_within_limits(self, weights: pd.Series) -> None:
        tol = 1e-8
        gross = float(weights.abs().sum())
        net = float(weights.sum())
        if gross > self.cfg.max_gross + tol:
            raise AssertionError(f"gross {gross:.6f} exceeds cap {self.cfg.max_gross}")
        if abs(net) > self.cfg.max_net + tol:
            raise AssertionError(f"net {net:.6f} exceeds cap {self.cfg.max_net}")
        worst = float(weights.abs().max()) if len(weights) else 0.0
        if worst > self.cfg.max_weight + tol:
            raise AssertionError(f"weight {worst:.6f} exceeds cap {self.cfg.max_weight}")


def apply_min_trade(
    target: pd.Series, current: pd.Series, min_trade: float
) -> pd.Series:
    """Suppress rebalances smaller than ``min_trade`` in weight terms.

    Trading costs are paid on every basis point of turnover, so churning a
    position by 0.1% to chase a signal that moved by noise is a guaranteed loss.
    """
    aligned_current = current.reindex(target.index).fillna(0.0)
    delta = target - aligned_current
    keep = delta.abs() >= min_trade
    return target.where(keep, aligned_current)


def weights_to_shares(
    weights: pd.Series, prices: pd.Series, equity: float
) -> pd.Series:
    """Convert target weights to whole-share target positions."""
    if equity <= 0:
        return pd.Series(0, index=weights.index, dtype="int64")
    notional = weights * equity
    valid = prices.reindex(weights.index).replace(0.0, np.nan)
    shares = (notional / valid).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return np.trunc(shares).astype("int64")
