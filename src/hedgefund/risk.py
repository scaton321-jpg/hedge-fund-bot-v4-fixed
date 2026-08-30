"""Pre-trade risk checks and the kill switch.

Risk limits are *fail-closed*: if a limit cannot be evaluated (missing equity,
unreadable state), the answer is "do not trade". A risk engine that silently
passes when it is confused is worse than no risk engine, because it is trusted.

Once a hard limit trips the engine latches into a halted state. Clearing it is
deliberately a human action - restart the process, or delete the kill file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .config import RiskConfig
from .errors import RiskLimitBreached
from .logging_utils import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    reason: str = ""
    breached_limit: str = ""

    def __bool__(self) -> bool:
        return self.allowed


ALLOWED = RiskDecision(True)


@dataclass
class RiskEngine:
    cfg: RiskConfig

    peak_equity: float = 0.0
    halted: bool = False
    halt_reason: str = ""
    _last_equity: float | None = field(default=None, init=False)

    def reset(self, equity: float) -> None:
        self.peak_equity = float(equity)
        self._last_equity = float(equity)
        self.halted = False
        self.halt_reason = ""

    # -- observation ------------------------------------------------------
    def observe(self, equity: float) -> None:
        """Record a new equity mark. Call once per bar, before checking."""
        equity = float(equity)
        self.peak_equity = max(self.peak_equity, equity)
        self._last_equity = equity

    @property
    def drawdown(self) -> float:
        if self.peak_equity <= 0 or self._last_equity is None:
            return 0.0
        return max(0.0, 1.0 - self._last_equity / self.peak_equity)

    # -- checks -----------------------------------------------------------
    def check(
        self,
        *,
        equity: float,
        prev_equity: float | None = None,
        weights: pd.Series | None = None,
        timestamp: pd.Timestamp | None = None,
    ) -> RiskDecision:
        """Evaluate every limit. Latches ``halted`` on a hard breach."""
        if self.halted:
            return RiskDecision(False, self.halt_reason, "halted")

        if self.kill_switch_active():
            return self._halt("kill switch file present", "kill_switch")

        if equity is None or not pd.notna(equity):
            return self._halt("equity is unknown; refusing to trade", "equity_unknown")

        if equity <= 0:
            return self._halt(f"equity is non-positive ({equity:.2f})", "equity_wipeout")

        drawdown = (
            max(0.0, 1.0 - equity / self.peak_equity) if self.peak_equity > 0 else 0.0
        )
        if drawdown > self.cfg.max_drawdown:
            return self._halt(
                f"drawdown {drawdown:.2%} exceeds limit {self.cfg.max_drawdown:.2%}",
                "max_drawdown",
            )

        if prev_equity is not None and prev_equity > 0:
            daily = 1.0 - equity / prev_equity
            if daily > self.cfg.max_daily_loss:
                return self._halt(
                    f"daily loss {daily:.2%} exceeds limit {self.cfg.max_daily_loss:.2%}",
                    "max_daily_loss",
                )

        if weights is not None and len(weights):
            leverage = float(weights.abs().sum())
            if leverage > self.cfg.max_leverage + 1e-9:
                # Not latched: the order is rejected, but the book is fine.
                return RiskDecision(
                    False,
                    f"leverage {leverage:.2f} exceeds limit {self.cfg.max_leverage:.2f}",
                    "max_leverage",
                )

        return ALLOWED

    def enforce(self, decision: RiskDecision, timestamp: pd.Timestamp | None = None) -> None:
        """Raise if trading is not allowed and the config says to halt."""
        if decision.allowed:
            return
        log.error(
            "risk check failed",
            extra={
                "reason": decision.reason,
                "limit": decision.breached_limit,
                "timestamp": str(timestamp) if timestamp is not None else "",
            },
        )
        if self.cfg.halt_on_breach:
            raise RiskLimitBreached(decision.reason)

    def kill_switch_active(self) -> bool:
        path = Path(self.cfg.kill_switch_file)
        try:
            return path.exists()
        except OSError as exc:
            # Cannot tell -> assume the worst.
            log.error("kill switch unreadable; treating as active", extra={"error": repr(exc)})
            return True

    def trip_kill_switch(self, reason: str = "manual") -> None:
        path = Path(self.cfg.kill_switch_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{reason}\n")
        log.critical("kill switch engaged", extra={"reason": reason})

    def clear_kill_switch(self) -> None:
        Path(self.cfg.kill_switch_file).unlink(missing_ok=True)
        log.warning("kill switch cleared")

    def _halt(self, reason: str, limit: str) -> RiskDecision:
        self.halted = True
        self.halt_reason = reason
        log.critical("trading halted", extra={"reason": reason, "limit": limit})
        return RiskDecision(False, reason, limit)
