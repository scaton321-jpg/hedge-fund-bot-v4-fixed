from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from hedgefund import metrics
from hedgefund.errors import HedgeFundError
from hedgefund.state import BotState, load_state, save_state


@pytest.fixture
def flat_equity() -> pd.Series:
    index = pd.bdate_range("2022-01-03", periods=300)
    return pd.Series(1_000_000.0, index=index)


@pytest.fixture
def growing_equity() -> pd.Series:
    index = pd.bdate_range("2022-01-03", periods=504)
    return pd.Series(1_000_000.0 * 1.0004 ** np.arange(504), index=index)


def test_total_return_and_cagr(growing_equity):
    assert metrics.total_return(growing_equity) == pytest.approx(1.0004**503 - 1)
    assert metrics.cagr(growing_equity) == pytest.approx(1.0004**252 - 1, rel=1e-6)


def test_zero_volatility_gives_no_sharpe(flat_equity):
    returns = metrics.to_returns(flat_equity)
    assert np.isnan(metrics.sharpe_ratio(returns))


def test_short_series_refuse_to_report_ratios():
    short = pd.Series([1.0, 1.01, 1.02])
    assert np.isnan(metrics.sharpe_ratio(metrics.to_returns(short)))
    assert np.isnan(metrics.annual_volatility(metrics.to_returns(short)))


def test_max_drawdown_matches_a_hand_computed_case():
    equity = pd.Series([100.0, 120.0, 60.0, 90.0], index=pd.bdate_range("2022-01-03", periods=4))
    assert metrics.max_drawdown(equity) == pytest.approx(-0.5)


def test_drawdown_series_is_never_positive(growing_equity):
    assert (metrics.drawdown_series(growing_equity) <= 1e-12).all()


def test_sharpe_of_a_known_series():
    rng = np.random.default_rng(0)
    daily = pd.Series(rng.normal(0.001, 0.01, 5000))
    assert metrics.sharpe_ratio(daily) == pytest.approx(0.001 / 0.01 * np.sqrt(252), rel=0.1)


def test_var_is_the_left_tail():
    returns = pd.Series(np.linspace(-0.10, 0.10, 201))
    assert metrics.value_at_risk(returns, 0.95) == pytest.approx(-0.09, abs=1e-3)
    assert metrics.conditional_value_at_risk(returns, 0.95) < metrics.value_at_risk(returns)


def test_turnover_of_a_static_book_is_zero():
    weights = pd.DataFrame(0.1, index=pd.bdate_range("2022-01-03", periods=50), columns=list("AB"))
    assert metrics.turnover(weights) == pytest.approx(0.0)


def test_turnover_counts_one_way_notional():
    index = pd.bdate_range("2022-01-03", periods=3)
    weights = pd.DataFrame({"A": [0.0, 1.0, 0.0]}, index=index)
    # Two moves of 1.0 gross over two periods -> 0.5 one-way per period.
    assert metrics.turnover(weights, periods_per_year=2) == pytest.approx(1.0)


def test_summary_covers_every_headline_number(growing_equity):
    weights = pd.DataFrame(
        0.05, index=growing_equity.index, columns=[f"S{i}" for i in range(10)]
    )
    stats = metrics.summary(growing_equity, weights)
    for key in ("sharpe", "max_drawdown", "cagr", "turnover", "avg_gross", "var_95"):
        assert key in stats
    assert metrics.format_summary(stats).count("\n") >= 10


def test_summary_of_an_empty_curve_is_all_nan():
    stats = metrics.summary(pd.Series(dtype="float64"))
    assert np.isnan(stats["sharpe"])
    assert metrics.format_summary(stats)


# -- state ----------------------------------------------------------------
def test_state_roundtrip(tmp_path):
    path = tmp_path / "state.json"
    state = BotState(cash=5.0, positions={"AAA": 3}, as_of="2024-01-02", peak_equity=10.0)
    save_state(state, path)
    assert load_state(path) == state


def test_missing_state_is_not_an_error(tmp_path):
    assert load_state(tmp_path / "absent.json") is None


def test_corrupt_state_raises_rather_than_returning_a_default(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{not json")
    with pytest.raises(HedgeFundError, match="unreadable"):
        load_state(path)


def test_newer_state_version_is_refused(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"version": 99, "cash": 1.0}))
    with pytest.raises(HedgeFundError, match="version"):
        load_state(path)


def test_unknown_state_fields_are_ignored(tmp_path):
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"version": 1, "cash": 2.0, "from_the_future": True}))
    assert load_state(path).cash == 2.0


def test_save_leaves_no_temp_files_behind(tmp_path):
    save_state(BotState(cash=1.0), tmp_path / "state.json")
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_save_replaces_the_previous_state_atomically(tmp_path):
    path = tmp_path / "state.json"
    save_state(BotState(cash=1.0), path)
    save_state(BotState(cash=2.0), path)
    assert load_state(path).cash == 2.0
