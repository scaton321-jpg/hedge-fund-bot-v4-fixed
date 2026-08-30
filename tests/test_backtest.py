"""Backtester behaviour, including the invariant the whole design exists for:
a decision made on bar t is filled on bar t+1, never on bar t.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from hedgefund.backtest import run_backtest
from hedgefund.config import BacktestConfig, ExecutionConfig, RiskConfig
from hedgefund.research import build_dataset, walk_forward


@pytest.fixture(scope="module")
def predictions(market_data, config):
    return walk_forward(build_dataset(market_data, config), config).predictions


@pytest.fixture(scope="module")
def result(market_data, config, predictions):
    return run_backtest(config, market_data, predictions)


def test_backtest_produces_a_full_equity_curve(result, market_data):
    assert len(result.equity) == len(market_data.index)
    assert result.equity.notna().all()
    assert (result.equity > 0).all()


def test_something_actually_traded(result):
    assert result.n_rebalances > 0
    assert len(result.fills) > 0


def test_every_fill_happens_at_the_next_bars_open(result, market_data, config):
    """The core anti-lookahead invariant, checked fill by fill."""
    opens = market_data.field("open")
    index = market_data.index
    slip = config.execution.slippage_bps * 1e-4

    assert len(result.fills) > 100
    for timestamp, row in result.fills.iterrows():
        decision = row["decision_time"]
        # The fill bar is the one immediately after the decision bar.
        assert index.get_loc(timestamp) == index.get_loc(decision) + 1

        sign = 1 if row["side"] == "buy" else -1
        implied_open = row["price"] / (1.0 + sign * slip)
        assert implied_open == pytest.approx(opens.loc[timestamp, row["symbol"]], rel=1e-9)


def test_no_fill_is_priced_off_the_decision_bars_close(result, market_data):
    """A stricter restatement: the signal bar's close never sets a fill price."""
    closes = market_data.close
    for timestamp, row in result.fills.iterrows():
        decision_close = closes.loc[row["decision_time"], row["symbol"]]
        assert row["price"] != pytest.approx(decision_close, rel=1e-12)


def test_no_trading_during_warmup(result, market_data, config):
    first_fill = result.fills.index.min()
    assert first_fill > market_data.index[config.backtest.warmup_bars]


def test_trading_only_starts_once_predictions_exist(result, predictions):
    first_prediction = predictions.dropna().index.get_level_values("timestamp").min()
    assert result.fills.index.min() > first_prediction - pd.Timedelta(days=10)


def test_backtest_is_deterministic(config, market_data, predictions):
    a = run_backtest(config, market_data, predictions)
    b = run_backtest(config, market_data, predictions)
    pd.testing.assert_series_equal(a.equity, b.equity)
    assert a.stats["sharpe"] == pytest.approx(b.stats["sharpe"], nan_ok=True)


def test_no_predictions_means_no_trades(config, market_data, predictions):
    empty = pd.Series(np.nan, index=predictions.index, dtype="float64")
    result = run_backtest(config, market_data, empty)
    assert result.n_rebalances == 0
    assert len(result.fills) == 0
    assert result.equity.nunique() == 1  # untouched cash


def test_costs_are_actually_charged(config, market_data, predictions):
    free = dataclasses.replace(
        config, execution=ExecutionConfig(commission_bps=0.0, slippage_bps=0.0)
    )
    costly = dataclasses.replace(
        config, execution=ExecutionConfig(commission_bps=20.0, slippage_bps=50.0)
    )
    assert (
        run_backtest(costly, market_data, predictions).equity.iloc[-1]
        < run_backtest(free, market_data, predictions).equity.iloc[-1]
    )
    assert run_backtest(costly, market_data, predictions).execution_stats[
        "total_commission"
    ] > 0


def test_gross_exposure_stays_near_the_cap(result, config):
    traded = result.weights.loc[result.active_start:]
    gross = traded.abs().sum(axis=1)
    # Weights drift between rebalances, so allow headroom over the target cap.
    assert gross.max() < config.portfolio.max_gross * 1.5


def test_risk_halt_flattens_the_book_and_stops(config, market_data, predictions):
    trigger_early = dataclasses.replace(
        config,
        risk=RiskConfig(max_drawdown=0.001, max_daily_loss=0.001, max_leverage=1.5),
    )
    result = run_backtest(trigger_early, market_data, predictions)
    assert result.halted
    assert result.halt_reason
    # Once halted the book is closed out and stays closed.
    tail = result.weights.iloc[-1]
    assert tail.abs().sum() == pytest.approx(0.0, abs=1e-9)


def test_stats_cover_only_the_traded_window(result, market_data):
    assert result.active_start is not None
    assert result.active_start > market_data.index[0]
    assert result.stats["n_periods"] < len(market_data.index)


def test_rebalance_frequency_is_respected(config, market_data, predictions):
    rare = dataclasses.replace(
        config, backtest=dataclasses.replace(config.backtest, rebalance_every=60)
    )
    often = dataclasses.replace(
        config, backtest=dataclasses.replace(config.backtest, rebalance_every=2)
    )
    assert (
        run_backtest(rare, market_data, predictions).n_rebalances
        < run_backtest(often, market_data, predictions).n_rebalances
    )


def test_fills_frame_has_the_expected_shape(result):
    assert set(result.fills.columns) >= {
        "decision_time", "symbol", "side", "quantity", "price", "commission", "slippage"
    }
    assert (result.fills["quantity"] > 0).all()
    assert set(result.fills["side"]) <= {"buy", "sell"}


def test_zero_capital_is_rejected_before_a_run_starts():
    from hedgefund.config import Config
    from hedgefund.errors import ConfigError

    with pytest.raises(ConfigError, match="initial_capital"):
        Config(backtest=BacktestConfig(initial_capital=0.0))
