from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from hedgefund.config import PortfolioConfig
from hedgefund.portfolio import (
    PortfolioConstructor,
    apply_min_trade,
    weights_to_shares,
)

SYMBOLS = [f"S{i}" for i in range(10)]


@pytest.fixture
def cfg() -> PortfolioConfig:
    return PortfolioConfig(
        max_gross=1.0, max_net=0.2, max_weight=0.15, target_vol=0.10, vol_lookback=60
    )


@pytest.fixture
def returns() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(0, 0.012, (120, len(SYMBOLS))), columns=SYMBOLS)


def _scores(seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.standard_normal(len(SYMBOLS)), index=SYMBOLS)


def test_respects_every_limit(cfg, returns):
    pc = PortfolioConstructor(cfg)
    for seed in range(25):
        w = pc.target_weights(_scores(seed), returns)
        assert w.abs().sum() <= cfg.max_gross + 1e-9
        assert abs(w.sum()) <= cfg.max_gross + 1e-9
        assert w.abs().max() <= cfg.max_weight + 1e-9


def test_concentrated_score_is_capped(cfg, returns):
    scores = pd.Series(0.0, index=SYMBOLS)
    scores.iloc[0] = 500.0
    w = PortfolioConstructor(cfg).target_weights(scores, returns)
    assert w.abs().max() <= cfg.max_weight + 1e-9


@pytest.mark.parametrize("seed", range(25))
def test_long_short_book_respects_the_net_cap(cfg, returns, seed):
    w = PortfolioConstructor(cfg).target_weights(_scores(seed), returns)
    assert abs(w.sum()) <= cfg.max_net + 1e-9


def test_net_cap_holds_when_every_name_is_pinned_at_its_weight_cap(returns):
    # max_weight * n == max_gross, so the per-name cap leaves no slack to shift.
    tight = PortfolioConfig(max_gross=1.0, max_net=0.1, max_weight=0.1, vol_lookback=60)
    scores = pd.Series(np.arange(len(SYMBOLS), dtype=float), index=SYMBOLS)
    w = PortfolioConstructor(tight).target_weights(scores, returns)
    assert abs(w.sum()) <= tight.max_net + 1e-9
    assert w.abs().max() <= tight.max_weight + 1e-9


def test_long_only_holds_no_shorts(cfg, returns):
    long_only = dataclasses.replace(cfg, long_short=False, max_net=1.0)
    w = PortfolioConstructor(long_only).target_weights(_scores(1), returns)
    assert (w >= -1e-12).all()
    assert w.sum() > 0


def test_ranking_is_preserved(cfg, returns):
    scores = _scores(7)
    w = PortfolioConstructor(cfg).target_weights(scores, returns)
    # Uncapped names must keep the ordering the model asked for.
    uncapped = w[w.abs() < cfg.max_weight - 1e-9]
    if len(uncapped) > 2:
        assert (scores[uncapped.index].rank().values.argsort()
                == uncapped.rank().values.argsort()).all()


def test_zero_scores_produce_no_position(cfg, returns):
    w = PortfolioConstructor(cfg).target_weights(pd.Series(0.0, index=SYMBOLS), returns)
    assert (w == 0).all()


def test_nan_scores_are_treated_as_no_view(cfg, returns):
    scores = _scores(2)
    scores.iloc[:3] = np.nan
    w = PortfolioConstructor(cfg).target_weights(scores, returns)
    assert np.isfinite(w).all()


def test_vol_targeting_scales_down_a_volatile_book(cfg):
    calm = pd.DataFrame(
        np.random.default_rng(1).normal(0, 0.002, (120, len(SYMBOLS))), columns=SYMBOLS
    )
    wild = calm * 25.0
    pc = PortfolioConstructor(cfg)
    scores = _scores(5)
    assert (
        pc.target_weights(scores, wild).abs().sum()
        < pc.target_weights(scores, calm).abs().sum()
    )


def test_vol_targeting_is_skipped_without_history(cfg):
    w = PortfolioConstructor(cfg).target_weights(_scores(0), None)
    assert w.abs().sum() <= cfg.max_gross + 1e-9


def test_vol_floor_prevents_absurd_leverage(cfg):
    frozen = pd.DataFrame(1e-12, index=range(120), columns=SYMBOLS)
    w = PortfolioConstructor(cfg).target_weights(_scores(0), frozen)
    assert w.abs().sum() <= cfg.max_gross + 1e-9


# -- helpers --------------------------------------------------------------
def test_min_trade_suppresses_small_rebalances():
    current = pd.Series([0.10, 0.10, 0.0], index=list("ABC"))
    target = pd.Series([0.1005, 0.20, 0.0], index=list("ABC"))
    out = apply_min_trade(target, current, min_trade=0.01)
    assert out["A"] == pytest.approx(0.10)   # 5bp move suppressed
    assert out["B"] == pytest.approx(0.20)   # 10pp move allowed
    assert out["C"] == pytest.approx(0.0)


def test_min_trade_handles_a_new_symbol():
    out = apply_min_trade(
        pd.Series([0.05], index=["NEW"]), pd.Series(dtype="float64"), min_trade=0.01
    )
    assert out["NEW"] == pytest.approx(0.05)


def test_weights_to_shares_truncates_toward_zero():
    shares = weights_to_shares(
        pd.Series([0.5, -0.5], index=list("AB")),
        pd.Series([3.0, 7.0], index=list("AB")),
        equity=1000.0,
    )
    assert shares["A"] == 166      # 500/3 = 166.67
    assert shares["B"] == -71      # -500/7 = -71.43
    assert shares.dtype == np.int64


def test_weights_to_shares_handles_zero_equity_and_bad_prices():
    assert (weights_to_shares(pd.Series([0.5]), pd.Series([10.0]), 0.0) == 0).all()
    out = weights_to_shares(
        pd.Series([0.5], index=["A"]), pd.Series([0.0], index=["A"]), 1000.0
    )
    assert out["A"] == 0
