"""Market data providers and validation."""

from .base import (
    OHLCV_COLUMNS,
    DataProvider,
    MarketData,
    validate_bars,
)
from .csv_provider import CsvProvider
from .synthetic import SyntheticProvider

__all__ = [
    "OHLCV_COLUMNS",
    "DataProvider",
    "MarketData",
    "validate_bars",
    "CsvProvider",
    "SyntheticProvider",
    "build_provider",
]


def build_provider(cfg):
    """Construct the provider named by ``cfg.data.provider``."""
    from ..errors import ConfigError

    provider = cfg.data.provider
    if provider == "synthetic":
        return SyntheticProvider(seed=cfg.data.seed)
    if provider == "csv":
        return CsvProvider(cfg.data.csv_dir)
    raise ConfigError(f"unknown data provider: {provider!r}")
