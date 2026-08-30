from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from hedgefund.config import RiskConfig
from hedgefund.errors import RiskLimitBreached
from hedgefund.risk import RiskEngine


@pytest.fixture
def cfg(tmp_path) -> RiskConfig:
    return RiskConfig(
        max_drawdown=0.10,
        max_daily_loss=0.03,
        max_leverage=1.5,
        kill_switch_file=str(tmp_path / "KILL"),
    )


def test_normal_conditions_allow_trading(cfg):
    engine = RiskEngine(cfg)
    engine.reset(1_000_000)
    engine.observe(1_010_000)
    assert engine.check(equity=1_010_000, prev_equity=1_000_000)


def test_drawdown_breach_halts(cfg):
    engine = RiskEngine(cfg)
    engine.reset(1_000_000)
    engine.observe(1_000_000)
    engine.observe(880_000)
    decision = engine.check(equity=880_000, prev_equity=1_000_000)
    assert not decision
    assert decision.breached_limit == "max_drawdown"
    assert engine.halted


def test_drawdown_measured_from_the_peak_not_the_start(cfg):
    engine = RiskEngine(cfg)
    engine.reset(1_000_000)
    for equity in (1_000_000, 2_000_000):
        engine.observe(equity)
    # prev_equity is omitted so the daily-loss limit cannot fire first and
    # mask what this test is about.
    # 1.85m is a gain on the start but a 7.5% drawdown from the 2m peak.
    assert engine.check(equity=1_850_000)
    assert not engine.check(equity=1_700_000)


def test_daily_loss_breach_halts(cfg):
    engine = RiskEngine(cfg)
    engine.reset(1_000_000)
    engine.observe(960_000)
    decision = engine.check(equity=960_000, prev_equity=1_000_000)
    assert decision.breached_limit == "max_daily_loss"


def test_halt_latches_until_reset(cfg):
    engine = RiskEngine(cfg)
    engine.reset(1_000_000)
    engine.observe(800_000)
    engine.check(equity=800_000, prev_equity=1_000_000)
    # Recovering does not un-halt: clearing a breach is a human decision.
    assert not engine.check(equity=1_500_000, prev_equity=800_000)
    engine.reset(1_500_000)
    assert engine.check(equity=1_500_000, prev_equity=1_500_000)


def test_leverage_breach_rejects_without_latching(cfg):
    engine = RiskEngine(cfg)
    engine.reset(1_000_000)
    engine.observe(1_000_000)
    weights = pd.Series([1.0, 1.0], index=["A", "B"])
    decision = engine.check(equity=1_000_000, weights=weights)
    assert decision.breached_limit == "max_leverage"
    assert not engine.halted
    assert engine.check(equity=1_000_000, weights=weights * 0.5)


def test_unknown_equity_fails_closed(cfg):
    engine = RiskEngine(cfg)
    engine.reset(1_000_000)
    decision = engine.check(equity=float("nan"))
    assert not decision
    assert decision.breached_limit == "equity_unknown"


def test_wiped_out_account_fails_closed(cfg):
    engine = RiskEngine(cfg)
    engine.reset(1_000_000)
    assert engine.check(equity=-5.0).breached_limit == "equity_wipeout"


def test_kill_switch_file_blocks_trading(cfg):
    engine = RiskEngine(cfg)
    engine.reset(1_000_000)
    engine.observe(1_000_000)
    assert engine.check(equity=1_000_000)

    engine.trip_kill_switch("manual test")
    engine2 = RiskEngine(cfg)
    engine2.reset(1_000_000)
    assert engine2.check(equity=1_000_000).breached_limit == "kill_switch"

    engine2.clear_kill_switch()
    engine3 = RiskEngine(cfg)
    engine3.reset(1_000_000)
    assert engine3.check(equity=1_000_000)


def test_unreadable_kill_switch_is_treated_as_active(cfg, monkeypatch):
    engine = RiskEngine(cfg)
    monkeypatch.setattr(
        "pathlib.Path.exists", lambda self: (_ for _ in ()).throw(OSError("nfs down"))
    )
    assert engine.kill_switch_active()


def test_enforce_raises_only_when_configured(cfg):
    engine = RiskEngine(cfg)
    engine.reset(1_000_000)
    engine.observe(800_000)
    decision = engine.check(equity=800_000, prev_equity=1_000_000)

    with pytest.raises(RiskLimitBreached):
        engine.enforce(decision)

    lenient = RiskEngine(dataclasses.replace(cfg, halt_on_breach=False))
    lenient.enforce(decision)  # logs, does not raise


def test_enforce_is_a_noop_when_allowed(cfg):
    engine = RiskEngine(cfg)
    engine.reset(1_000_000)
    engine.observe(1_000_000)
    engine.enforce(engine.check(equity=1_000_000))
