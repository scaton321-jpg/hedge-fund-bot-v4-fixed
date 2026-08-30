from __future__ import annotations

import dataclasses

import pytest

from hedgefund.config import Config
from hedgefund.errors import ConfigError


def test_defaults_are_valid():
    Config()


def test_shipped_config_is_valid():
    Config.load("config/default.yaml", use_env=False)


@pytest.mark.parametrize(
    "override, fragment",
    [
        ({"features": {"lag": 0}}, "lag must be >= 1"),
        ({"labels": {"horizon": 0}}, "horizon must be >= 1"),
        ({"portfolio": {"max_net": 5.0}}, "net cannot exceed"),
        ({"portfolio": {"max_weight": 0.0}}, "max_weight must be in"),
        ({"risk": {"max_drawdown": 0.0}}, "max_drawdown must be in"),
        ({"execution": {"mode": "live"}}, "allow_live"),
        ({"execution": {"max_participation": 0.0}}, "max_participation"),
        ({"backtest": {"initial_capital": -1.0}}, "initial_capital"),
        ({"cv": {"n_splits": 0}}, "n_splits must be >= 1"),
    ],
)
def test_invalid_values_are_rejected(override, fragment):
    with pytest.raises(ConfigError, match=fragment):
        Config.from_dict(override)


def test_unknown_keys_are_rejected_not_ignored():
    with pytest.raises(ConfigError, match="unknown key"):
        Config.from_dict({"risk": {"max_drawdwon": 0.1}})


def test_wrong_types_are_rejected():
    with pytest.raises(ConfigError, match="expected a number"):
        Config.from_dict({"portfolio": {"target_vol": "aggressive"}})


def test_warmup_must_cover_longest_window():
    with pytest.raises(ConfigError, match="warmup_bars"):
        Config.from_dict({"backtest": {"warmup_bars": 5}})


def test_live_mode_needs_two_switches():
    cfg = Config.from_dict({"execution": {"mode": "live", "allow_live": True}})
    assert cfg.execution.mode == "live"
    with pytest.raises(ConfigError):
        Config.from_dict({"execution": {"mode": "live", "allow_live": False}})


def test_env_overrides_are_typed(monkeypatch):
    monkeypatch.setenv("HEDGEFUND__PORTFOLIO__TARGET_VOL", "0.25")
    monkeypatch.setenv("HEDGEFUND__EXECUTION__COMMISSION_BPS", "3")
    cfg = Config.load("config/default.yaml")
    assert cfg.portfolio.target_vol == pytest.approx(0.25)
    assert cfg.execution.commission_bps == pytest.approx(3.0)


def test_missing_config_file():
    with pytest.raises(ConfigError, match="not found"):
        Config.load("does/not/exist.yaml")


def test_roundtrip_through_dict(config):
    assert Config.from_dict(config.to_dict()) == config


def test_max_weight_must_allow_target_gross():
    with pytest.raises(ConfigError, match="gross target is unreachable"):
        Config.from_dict({"data": {"symbols": ["A", "B"]}, "portfolio": {"max_weight": 0.1}})


def test_duplicate_symbols_rejected():
    with pytest.raises(ConfigError, match="duplicates"):
        Config.from_dict({"data": {"symbols": ["A", "A", "B"]}})
