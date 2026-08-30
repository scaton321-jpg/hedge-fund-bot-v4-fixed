"""Order and fill types, plus the broker interface.

Every order carries a ``client_order_id`` derived deterministically from
(session, timestamp, symbol, side, quantity). Retrying a submission after a
timeout therefore reuses the same id, and a broker that honours it will not
open the position twice. Duplicate fills from a naive retry are one of the
few bugs in a trading system that can lose money faster than a bad signal.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, runtime_checkable

import pandas as pd

from ..errors import OrderRejected


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1

    @classmethod
    def for_quantity(cls, quantity: int) -> "Side":
        return cls.BUY if quantity > 0 else cls.SELL


def make_client_order_id(
    session_id: str,
    timestamp: pd.Timestamp,
    symbol: str,
    side: Side,
    quantity: int,
) -> str:
    payload = f"{session_id}|{timestamp.isoformat()}|{symbol}|{side.value}|{quantity}"
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


@dataclass(frozen=True)
class Order:
    symbol: str
    side: Side
    quantity: int
    timestamp: pd.Timestamp
    client_order_id: str
    order_type: str = "market"
    limit_price: float | None = None

    def __post_init__(self) -> None:
        if self.quantity <= 0:
            raise OrderRejected(
                f"{self.symbol}: quantity must be positive (side carries direction)"
            )
        if self.order_type not in {"market", "limit"}:
            raise OrderRejected(f"{self.symbol}: unsupported order type {self.order_type!r}")
        if self.order_type == "limit" and self.limit_price is None:
            raise OrderRejected(f"{self.symbol}: limit order needs a limit price")

    @property
    def signed_quantity(self) -> int:
        return self.side.sign * self.quantity

    @classmethod
    def from_delta(
        cls,
        symbol: str,
        delta_shares: int,
        timestamp: pd.Timestamp,
        session_id: str,
        **kwargs,
    ) -> "Order | None":
        """Build an order from a signed share delta. Returns None for a no-op."""
        if delta_shares == 0:
            return None
        side = Side.for_quantity(delta_shares)
        quantity = abs(int(delta_shares))
        return cls(
            symbol=symbol,
            side=side,
            quantity=quantity,
            timestamp=timestamp,
            client_order_id=make_client_order_id(
                session_id, timestamp, symbol, side, quantity
            ),
            **kwargs,
        )


@dataclass(frozen=True)
class Fill:
    client_order_id: str
    symbol: str
    side: Side
    quantity: int
    price: float
    commission: float
    slippage: float
    timestamp: pd.Timestamp
    """When the fill happened - the execution bar, not the decision bar."""

    decision_time: pd.Timestamp | None = None
    """The bar whose close produced this order. Always strictly before ``timestamp``."""

    duplicate: bool = False
    """True when this is a replay of an already-executed order id."""

    @property
    def signed_quantity(self) -> int:
        return self.side.sign * self.quantity

    @property
    def notional(self) -> float:
        return self.price * self.quantity

    @property
    def cash_delta(self) -> float:
        """Effect on cash: buys consume, sells release; costs always consume."""
        return -self.signed_quantity * self.price - self.commission


@runtime_checkable
class Broker(Protocol):
    """Minimum surface the backtester and the live loop both rely on."""

    @property
    def cash(self) -> float: ...  # pragma: no cover - protocol

    def positions(self) -> dict[str, int]: ...  # pragma: no cover

    def equity(self, prices: pd.Series) -> float: ...  # pragma: no cover

    def submit(self, order: Order, **kwargs) -> Fill | None: ...  # pragma: no cover


@dataclass
class ExecutionStats:
    orders_submitted: int = 0
    orders_filled: int = 0
    orders_rejected: int = 0
    orders_deduplicated: int = 0
    total_commission: float = 0.0
    total_slippage: float = 0.0
    total_notional: float = 0.0
    rejects_by_reason: dict[str, int] = field(default_factory=dict)

    def record_reject(self, reason: str) -> None:
        self.orders_rejected += 1
        self.rejects_by_reason[reason] = self.rejects_by_reason.get(reason, 0) + 1

    def as_dict(self) -> dict[str, float | int | dict[str, int]]:
        return {
            "orders_submitted": self.orders_submitted,
            "orders_filled": self.orders_filled,
            "orders_rejected": self.orders_rejected,
            "orders_deduplicated": self.orders_deduplicated,
            "total_commission": round(self.total_commission, 2),
            "total_slippage": round(self.total_slippage, 2),
            "total_notional": round(self.total_notional, 2),
            "rejects_by_reason": dict(self.rejects_by_reason),
        }
