"""Shared fixtures. Everything is synthetic and deterministic."""

from __future__ import annotations

import dataclasses

import pytest

from hedgefund.config import (
    BacktestConfig,
    CVConfig,
    Config,
    DataConfig,
    FeatureConfig,
    LabelConfig,
    PortfolioConfig,
)
from hedgefund.data import MarketData, SyntheticProvider
from hedgefund.logging_utils import setup_logging

setup_logging("CRITICAL", json_format=False)

SYMBOLS = [f"S{i:02d}" for i in range(8)]


@pytest.fixture(scope="session")
def config() -> Config:
    """Small, fast configuration with short windows."""
    return Config(
        data=DataConfig(symbols=SYMBOLS, start="2019-01-01", end="2022-12-31", seed=11),
        features=FeatureConfig(
            momentum_windows=[3, 10, 21],
            vol_window=10,
            rsi_window=7,
            mean_reversion_window=5,
            volume_window=10,
            lag=1,
        ),
        labels=LabelConfig(horizon=3, winsorize=0.01),
        cv=CVConfig(n_splits=3, min_train_bars=250, test_bars=120, embargo_bars=4),
        portfolio=PortfolioConfig(
            max_weight=0.2, max_gross=1.0, max_net=0.3, vol_lookback=30
        ),
        backtest=BacktestConfig(warmup_bars=60, rebalance_every=5),
    )


@pytest.fixture(scope="session")
def market_data(config: Config) -> MarketData:
    provider = SyntheticProvider(seed=config.data.seed)
    frames = provider.fetch(config.data.symbols, config.data.start, config.data.end)
    return MarketData.from_frames(frames)


@pytest.fixture
def replace():
    """Shorthand for building a variant of a frozen config."""
    return dataclasses.replace
