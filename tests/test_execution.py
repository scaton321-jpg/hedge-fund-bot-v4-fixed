from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from hedgefund.config import ExecutionConfig
from hedgefund.errors import InsufficientFunds, OrderRejected
from hedgefund.execution import Order, PaperBroker, Side, make_client_order_id

TS = pd.Timestamp("2024-03-01")
PRICES = pd.Series({"AAA": 100.0, "BBB": 50.0})


@pytest.fixture
def cfg() -> ExecutionConfig:
    return ExecutionConfig(commission_bps=1.0, slippage_bps=10.0, max_participation=0.1)


@pytest.fixture
def broker(cfg) -> PaperBroker:
    return PaperBroker(cfg, starting_cash=1_000_000.0, max_leverage=2.0)


def _order(symbol="AAA", delta=100, ts=TS, session="s") -> Order:
    return Order.from_delta(symbol, delta, ts, session)


# -- order construction ---------------------------------------------------
def test_order_from_delta_encodes_direction_in_the_side():
    assert _order(delta=10).side is Side.BUY
    assert _order(delta=-10).side is Side.SELL
    assert _order(delta=-10).quantity == 10
    assert _order(delta=0) is None


def test_negative_quantity_is_rejected():
    with pytest.raises(OrderRejected, match="quantity must be positive"):
        Order("AAA", Side.BUY, -5, TS, "cid")


def test_limit_order_needs_a_price():
    with pytest.raises(OrderRejected, match="limit price"):
        Order("AAA", Side.BUY, 5, TS, "cid", order_type="limit")


def test_client_order_id_is_deterministic_and_specific():
    a = make_client_order_id("s", TS, "AAA", Side.BUY, 100)
    assert a == make_client_order_id("s", TS, "AAA", Side.BUY, 100)
    assert a != make_client_order_id("s", TS, "AAA", Side.SELL, 100)
    assert a != make_client_order_id("s", TS, "AAA", Side.BUY, 101)
    assert a != make_client_order_id("other", TS, "AAA", Side.BUY, 100)


# -- fills ----------------------------------------------------------------
def test_slippage_always_works_against_the_order(broker):
    buy = broker.submit(_order(delta=100), price=100.0, mark_prices=PRICES)
    sell = broker.submit(
        _order(delta=-100, ts=TS + pd.Timedelta(days=1)), price=100.0, mark_prices=PRICES
    )
    assert buy.price > 100.0
    assert sell.price < 100.0
    assert buy.price == pytest.approx(100.0 * 1.001)
    assert sell.price == pytest.approx(100.0 * 0.999)


def test_commission_and_cash_accounting(broker):
    fill = broker.submit(_order(delta=100), price=100.0, mark_prices=PRICES)
    assert fill.commission == pytest.approx(fill.price * 100 * 1e-4)
    assert broker.cash == pytest.approx(1_000_000.0 - fill.price * 100 - fill.commission)
    assert broker.position("AAA") == 100


def test_selling_releases_cash(broker):
    broker.submit(_order(delta=-100), price=100.0, mark_prices=PRICES)
    assert broker.cash > 1_000_000.0 * 0.99
    assert broker.position("AAA") == -100


def test_equity_is_cash_plus_marked_positions(broker):
    broker.submit(_order(delta=100), price=100.0, mark_prices=PRICES)
    assert broker.equity(PRICES) == pytest.approx(broker.cash + 100 * 100.0)


def test_equity_requires_a_price_for_every_holding(broker):
    broker.submit(_order(delta=100), price=100.0, mark_prices=PRICES)
    with pytest.raises(OrderRejected, match="cannot mark position"):
        broker.equity(pd.Series({"BBB": 50.0}))


def test_duplicate_order_id_does_not_trade_twice(broker):
    order = _order(delta=100)
    first = broker.submit(order, price=100.0, mark_prices=PRICES)
    second = broker.submit(order, price=100.0, mark_prices=PRICES)
    assert second.duplicate
    assert not first.duplicate
    assert broker.position("AAA") == 100
    assert broker.stats.orders_deduplicated == 1


def test_participation_cap_truncates_the_order(broker):
    fill = broker.submit(_order(delta=10_000), price=100.0, bar_volume=1_000.0,
                         mark_prices=PRICES)
    assert fill.quantity == 100        # 10% of 1,000
    assert broker.position("AAA") == 100


def test_no_volume_means_no_fill(broker):
    assert broker.submit(_order(delta=100), price=100.0, bar_volume=0.0) is None
    assert broker.positions() == {}
    assert broker.stats.rejects_by_reason["no_liquidity"] == 1


def test_bad_price_is_rejected(broker):
    with pytest.raises(OrderRejected, match="no valid execution price"):
        broker.submit(_order(delta=100), price=float("nan"))
    with pytest.raises(OrderRejected):
        broker.submit(_order(delta=100, ts=TS + pd.Timedelta(days=1)), price=-5.0)


def test_leverage_limit_blocks_an_oversized_order(broker):
    with pytest.raises(InsufficientFunds, match="leverage"):
        broker.submit(_order(delta=30_000), price=100.0, mark_prices=PRICES)
    assert broker.positions() == {}
    assert broker.stats.rejects_by_reason["leverage"] == 1


def test_leverage_check_is_skipped_without_marks(broker):
    fill = broker.submit(_order(delta=30_000), price=100.0)
    assert fill is not None


def test_execution_timestamp_is_separate_from_the_decision_time(broker):
    executed_at = TS + pd.Timedelta(days=1)
    fill = broker.submit(
        _order(delta=100), price=100.0, mark_prices=PRICES, executed_at=executed_at
    )
    assert fill.decision_time == TS
    assert fill.timestamp == executed_at


def test_zero_cost_config_fills_at_the_reference_price():
    broker = PaperBroker(
        ExecutionConfig(commission_bps=0.0, slippage_bps=0.0), starting_cash=100_000.0
    )
    fill = broker.submit(_order(delta=10), price=42.0)
    assert fill.price == pytest.approx(42.0)
    assert fill.commission == 0.0
    assert broker.cash == pytest.approx(100_000.0 - 420.0)


def test_stats_track_costs(broker):
    broker.submit(_order(delta=100), price=100.0, mark_prices=PRICES)
    stats = broker.stats.as_dict()
    assert stats["orders_filled"] == 1
    assert stats["total_commission"] > 0
    assert stats["total_slippage"] > 0


def test_starting_cash_must_be_positive(cfg):
    with pytest.raises(ValueError):
        PaperBroker(cfg, starting_cash=0.0)
