"""Paper broker: simulated fills with explicit, conservative cost assumptions.

Backtests flatter themselves in three standard ways - filling at a price that
was not available, ignoring market impact, and pretending unlimited size can
trade. This broker pushes back on all three:

* fills happen at the **next** bar's open, never at the close that generated
  the signal;
* every fill pays half-spread slippage *against* the order, plus commission;
* order size is capped at a share of the bar's volume, and the unfilled
  remainder is dropped rather than silently assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ..config import ExecutionConfig
from ..errors import InsufficientFunds, OrderRejected
from ..logging_utils import get_logger
from .base import ExecutionStats, Fill, Order, Side

log = get_logger(__name__)

BPS = 1e-4


@dataclass
class PaperBroker:
    """In-memory broker. Deterministic given the same bars and orders."""

    cfg: ExecutionConfig
    starting_cash: float = 10_000_000.0
    max_leverage: float = 1.5

    _cash: float = field(init=False)
    _positions: dict[str, int] = field(default_factory=dict, init=False)
    _fills: list[Fill] = field(default_factory=list, init=False)
    _seen: dict[str, Fill] = field(default_factory=dict, init=False)
    stats: ExecutionStats = field(default_factory=ExecutionStats, init=False)

    def __post_init__(self) -> None:
        if self.starting_cash <= 0:
            raise ValueError("starting_cash must be positive")
        self._cash = float(self.starting_cash)

    # -- state ------------------------------------------------------------
    @property
    def cash(self) -> float:
        return self._cash

    def positions(self) -> dict[str, int]:
        return {s: q for s, q in self._positions.items() if q != 0}

    def position(self, symbol: str) -> int:
        return int(self._positions.get(symbol, 0))

    @property
    def fills(self) -> list[Fill]:
        return list(self._fills)

    def market_value(self, prices: pd.Series) -> float:
        total = 0.0
        for symbol, quantity in self._positions.items():
            price = prices.get(symbol)
            if price is None or not pd.notna(price):
                raise OrderRejected(f"{symbol}: cannot mark position without a price")
            total += quantity * float(price)
        return total

    def equity(self, prices: pd.Series) -> float:
        return self._cash + self.market_value(prices)

    def weights(self, prices: pd.Series) -> pd.Series:
        equity = self.equity(prices)
        if equity <= 0:
            return pd.Series(0.0, index=prices.index, dtype="float64")
        values = {
            symbol: self._positions.get(symbol, 0) * float(price)
            for symbol, price in prices.items()
        }
        return pd.Series(values, dtype="float64") / equity

    # -- execution --------------------------------------------------------
    def submit(
        self,
        order: Order,
        *,
        price: float,
        bar_volume: float | None = None,
        mark_prices: pd.Series | None = None,
        executed_at: pd.Timestamp | None = None,
    ) -> Fill | None:
        """Execute ``order`` at ``price`` (the next bar's open).

        Returns the resulting :class:`Fill`, or ``None`` if nothing traded.
        Re-submitting an id that already filled returns the original fill with
        ``duplicate=True`` and changes no state.
        """
        self.stats.orders_submitted += 1

        if order.client_order_id in self._seen:
            self.stats.orders_deduplicated += 1
            original = self._seen[order.client_order_id]
            log.warning(
                "duplicate order id ignored",
                extra={"client_order_id": order.client_order_id, "symbol": order.symbol},
            )
            return Fill(**{**original.__dict__, "duplicate": True})

        if price is None or not pd.notna(price) or price <= 0:
            self.stats.record_reject("bad_price")
            raise OrderRejected(f"{order.symbol}: no valid execution price")

        quantity = self._apply_participation_cap(order, bar_volume)
        if quantity == 0:
            self.stats.record_reject("no_liquidity")
            log.warning(
                "order dropped: no tradable size",
                extra={"symbol": order.symbol, "bar_volume": bar_volume},
            )
            return None

        fill_price = self._fill_price(order.side, price)
        slippage = abs(fill_price - price) * quantity
        commission = fill_price * quantity * self.cfg.commission_bps * BPS

        signed = order.side.sign * quantity
        cash_after = self._cash - signed * fill_price - commission

        if mark_prices is not None:
            self._check_leverage(order.symbol, signed, cash_after, mark_prices)

        self._cash = cash_after
        self._positions[order.symbol] = self.position(order.symbol) + signed

        fill = Fill(
            client_order_id=order.client_order_id,
            symbol=order.symbol,
            side=order.side,
            quantity=quantity,
            price=fill_price,
            commission=commission,
            slippage=slippage,
            timestamp=executed_at if executed_at is not None else order.timestamp,
            decision_time=order.timestamp,
        )
        self._fills.append(fill)
        self._seen[order.client_order_id] = fill

        self.stats.orders_filled += 1
        self.stats.total_commission += commission
        self.stats.total_slippage += slippage
        self.stats.total_notional += fill.notional

        log.debug(
            "filled",
            extra={
                "symbol": order.symbol,
                "side": order.side.value,
                "qty": quantity,
                "price": round(fill_price, 4),
                "commission": round(commission, 2),
            },
        )
        return fill

    # -- helpers ----------------------------------------------------------
    def _apply_participation_cap(self, order: Order, bar_volume: float | None) -> int:
        if bar_volume is None or not pd.notna(bar_volume):
            return order.quantity
        cap = int(max(0.0, float(bar_volume)) * self.cfg.max_participation)
        if order.quantity <= cap:
            return order.quantity
        if cap > 0:
            log.info(
                "order truncated by participation cap",
                extra={
                    "symbol": order.symbol,
                    "requested": order.quantity,
                    "filled": cap,
                },
            )
        return cap

    def _fill_price(self, side: Side, reference: float) -> float:
        """Slippage always works against the order."""
        return float(reference) * (1.0 + side.sign * self.cfg.slippage_bps * BPS)

    def _check_leverage(
        self, symbol: str, signed: int, cash_after: float, mark_prices: pd.Series
    ) -> None:
        projected = dict(self._positions)
        projected[symbol] = projected.get(symbol, 0) + signed

        gross = 0.0
        net_value = 0.0
        for held, quantity in projected.items():
            price = mark_prices.get(held)
            if price is None or not pd.notna(price):
                continue
            gross += abs(quantity * float(price))
            net_value += quantity * float(price)

        equity = cash_after + net_value
        if equity <= 0:
            self.stats.record_reject("equity_wipeout")
            raise InsufficientFunds(
                f"{symbol}: order would take equity to {equity:,.2f}"
            )
        leverage = gross / equity
        if leverage > self.max_leverage + 1e-9:
            self.stats.record_reject("leverage")
            raise InsufficientFunds(
                f"{symbol}: order would lift leverage to {leverage:.2f}x "
                f"(limit {self.max_leverage:.2f}x)"
            )
