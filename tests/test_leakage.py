"""Leakage tests.

These are the tests that matter. A strategy backtest can be wrong in a hundred
boring ways that cost you an afternoon; it can be wrong in exactly one way that
costs you the fund, and that is by letting information from the future reach a
decision made in the past.

Each test below states one invariant and checks it empirically rather than by
inspection, because "I read the code and it looks fine" is how leakage survives
code review.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from hedgefund.config import Config, FeatureConfig
from hedgefund.data import MarketData, SyntheticProvider
from hedgefund.errors import LeakageError
from hedgefund.features import (
    SYMBOL_LEVEL,
    TIME_LEVEL,
    build_features,
    raw_feature_panels,
)
from hedgefund.labels import build_labels
from hedgefund.research import build_dataset, walk_forward
from hedgefund.validation import PurgedWalkForward, Split, verify_split


# -- features -------------------------------------------------------------
def test_features_at_t_do_not_change_when_the_future_is_truncated(market_data, config):
    """The point-in-time property, checked the only way that counts.

    Rebuild the features on a shortened history and confirm the rows that
    survive are bit-for-bit what the full-history build produced. Anything that
    peeks forward moves here.
    """
    full = build_features(market_data, config.features)
    cutoff = market_data.index[len(market_data.index) // 2]

    truncated = build_features(market_data.slice(end=cutoff), config.features)

    common = truncated.index.intersection(full.index)
    assert len(common) > 500
    pd.testing.assert_frame_equal(
        full.loc[common].sort_index(),
        truncated.loc[common].sort_index(),
        check_freq=False,
    )


def test_rewriting_future_prices_leaves_past_features_untouched(market_data, config):
    """A stronger version: keep the history, corrupt only the tail."""
    index = market_data.index
    split_at = len(index) - 60
    cutoff = index[split_at]

    corrupted_bars = {}
    for symbol, frame in market_data.bars.items():
        copy = frame.copy()
        tail = copy.index >= cutoff
        copy.loc[tail, ["open", "high", "low", "close"]] *= 3.7
        copy.loc[tail, "volume"] *= 11.0
        corrupted_bars[symbol] = copy
    corrupted = MarketData(corrupted_bars)

    before = build_features(market_data, config.features)
    after = build_features(corrupted, config.features)

    past = before.index.get_level_values(TIME_LEVEL) < cutoff
    pd.testing.assert_frame_equal(before[past], after[past], check_freq=False)


def test_lag_is_exactly_one_bar(market_data):
    """The lagged feature at bar t must equal the raw panel at bar t-1."""
    cfg = FeatureConfig(
        momentum_windows=[5],
        vol_window=10,
        rsi_window=7,
        mean_reversion_window=5,
        volume_window=10,
        lag=1,
        cross_sectional_rank=False,
    )
    raw = raw_feature_panels(market_data, cfg)
    built = build_features(market_data, cfg)

    symbol = market_data.symbols[0]
    index = market_data.index
    for name in ("mom_5", "vol", "rsi"):
        expected = raw[name][symbol].shift(1)
        actual = built[name].xs(symbol, level=SYMBOL_LEVEL).reindex(index)
        pd.testing.assert_series_equal(
            expected, actual, check_names=False, check_freq=False
        )


def test_larger_lag_shifts_further(market_data):
    base = FeatureConfig(
        momentum_windows=[5], vol_window=10, rsi_window=7,
        mean_reversion_window=5, volume_window=10, cross_sectional_rank=False,
    )
    one = build_features(market_data, dataclasses.replace(base, lag=1))
    three = build_features(market_data, dataclasses.replace(base, lag=3))
    symbol = market_data.symbols[0]
    a = one["mom_5"].xs(symbol, level=SYMBOL_LEVEL)
    b = three["mom_5"].xs(symbol, level=SYMBOL_LEVEL)
    pd.testing.assert_series_equal(
        a.shift(2), b, check_names=False, check_freq=False
    )


def test_zero_lag_is_refused(market_data):
    cfg = FeatureConfig.__new__(FeatureConfig)
    object.__setattr__(cfg, "lag", 0)
    with pytest.raises(LeakageError, match="lag must be >= 1"):
        build_features(market_data, cfg)


def test_returns_row_spans_the_previous_bar(market_data):
    returns = market_data.returns()
    close = market_data.close
    symbol = market_data.symbols[0]
    expected = close[symbol].iloc[5] / close[symbol].iloc[4] - 1.0
    assert returns[symbol].iloc[5] == pytest.approx(expected)


# -- labels ---------------------------------------------------------------
def test_label_is_the_forward_return_over_exactly_the_horizon(market_data, config):
    labels = build_labels(market_data, config.labels)
    close = market_data.close
    symbol = market_data.symbols[0]
    index = market_data.index
    horizon = config.labels.horizon

    at = index[300]
    expected = close[symbol].iloc[300 + horizon] / close[symbol].iloc[300] - 1.0
    # Winsorisation clips the tails, so compare loosely on a mid-sample point.
    assert labels.y.loc[(at, symbol)] == pytest.approx(expected, abs=0.05)


def test_known_at_is_the_bar_the_label_realises_on(market_data, config):
    labels = build_labels(market_data, config.labels)
    index = market_data.index
    horizon = config.labels.horizon
    symbol = market_data.symbols[0]
    for position in (10, 250, 600):
        at = index[position]
        assert labels.known_at.loc[(at, symbol)] == index[position + horizon]


def test_labels_at_the_end_of_history_are_unusable(market_data, config):
    labels = build_labels(market_data, config.labels)
    last = market_data.index[-1]
    assert pd.isna(labels.known_at.loc[(last, market_data.symbols[0])])
    assert pd.isna(labels.y.loc[(last, market_data.symbols[0])])


# -- cross-validation -----------------------------------------------------
def test_no_training_label_realises_inside_its_test_window(market_data, config):
    dataset = build_dataset(market_data, config)
    cv = PurgedWalkForward.from_config(config.cv)
    for split in cv.split(dataset.index, dataset.known_at):
        train_known = dataset.known_at[split.train_mask]
        assert (train_known < split.test_start).all()


def test_train_and_test_never_share_a_sample(market_data, config):
    dataset = build_dataset(market_data, config)
    cv = PurgedWalkForward.from_config(config.cv)
    for split in cv.split(dataset.index, dataset.known_at):
        assert not (split.train_mask & split.test_mask).any()
        train_times = split.train_mask[split.train_mask].index.get_level_values(TIME_LEVEL)
        assert train_times.max() < split.test_start


def test_gap_between_train_and_test_is_horizon_plus_embargo(market_data, config):
    dataset = build_dataset(market_data, config)
    bars = pd.DatetimeIndex(dataset.index.get_level_values(TIME_LEVEL).unique()).sort_values()
    cv = PurgedWalkForward.from_config(config.cv)

    for split in cv.split(dataset.index, dataset.known_at):
        last_train = split.train_mask[split.train_mask].index.get_level_values(TIME_LEVEL).max()
        gap = bars.get_loc(split.test_start) - bars.get_loc(last_train)
        assert gap == config.labels.horizon + config.cv.embargo_bars + 1


def test_folds_advance_chronologically(market_data, config):
    dataset = build_dataset(market_data, config)
    cv = PurgedWalkForward.from_config(config.cv)
    splits = list(cv.split(dataset.index, dataset.known_at))
    assert len(splits) == config.cv.n_splits
    for earlier, later in zip(splits, splits[1:]):
        assert earlier.test_end < later.test_start
        assert later.n_train > earlier.n_train  # expanding window


def test_verify_split_detects_an_injected_leak(market_data, config):
    dataset = build_dataset(market_data, config)
    cv = PurgedWalkForward.from_config(config.cv)
    split = next(iter(cv.split(dataset.index, dataset.known_at)))

    leaked = dataset.known_at.copy()
    train_rows = split.train_mask[split.train_mask].index
    leaked.loc[train_rows[-1]] = split.test_start + pd.Timedelta(days=1)

    with pytest.raises(LeakageError, match="inside the test window"):
        verify_split(split, pd.Series(pd.to_datetime(leaked.to_numpy()), index=leaked.index))


def test_walk_forward_predicts_only_on_test_bars(market_data, config):
    dataset = build_dataset(market_data, config)
    result = walk_forward(dataset, config)

    predicted = set(
        result.predictions.dropna().index.get_level_values(TIME_LEVEL).unique()
    )
    cv = PurgedWalkForward.from_config(config.cv)
    test_bars: set[pd.Timestamp] = set()
    for split in cv.split(dataset.index, dataset.known_at):
        test_bars |= set(
            split.test_mask[split.test_mask].index.get_level_values(TIME_LEVEL).unique()
        )
    assert predicted <= test_bars
    assert len(predicted) > 0


# -- positive control -----------------------------------------------------
def test_the_harness_would_notice_if_a_leak_were_introduced(market_data, config):
    """Feed the model the answer and confirm the scores go through the roof.

    Without this, a mean IC near zero is ambiguous: it could mean an honest
    weak signal, or a scoring bug that reports zero no matter what. Here the
    scoring demonstrably responds to information, so the low IC the real
    features produce is a statement about the features, not about the metric.
    """
    dataset = build_dataset(market_data, config)
    cheating = dataclasses.replace(
        dataset, X=dataset.X.assign(oracle=dataset.y)
    )
    result = walk_forward(cheating, config)
    assert result.mean_ic > 0.9

    honest = walk_forward(dataset, config)
    assert abs(honest.mean_ic) < 0.25
