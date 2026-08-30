"""End-to-end wiring: data -> dataset -> walk-forward -> backtest.

Kept separate from the CLI so the same pipeline can be driven from a notebook,
a test, or a scheduler without going through argument parsing.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import Config
from .data import build_provider
from .data.base import MarketData
from .data.cache import CachingProvider
from .errors import DataUnavailableError
from .logging_utils import get_logger
from .research import Dataset, WalkForwardResult, build_dataset, walk_forward
from .resilience import RetryPolicy, retry
from .backtest import BacktestResult, run_backtest

log = get_logger(__name__)


def load_market_data(cfg: Config, *, use_cache: bool = True) -> MarketData:
    provider = build_provider(cfg)
    if use_cache:
        provider = CachingProvider(provider, cache_dir=cfg.data.cache_dir)

    @retry(DataUnavailableError, RetryPolicy(attempts=3, base_delay=1.0, max_delay=8.0))
    def _fetch() -> dict[str, pd.DataFrame]:
        return provider.fetch(cfg.data.symbols, cfg.data.start, cfg.data.end)

    frames = _fetch()
    md = MarketData.from_frames(
        frames,
        max_missing_frac=cfg.data.max_missing_frac,
        max_stale_bars=cfg.data.max_stale_bars,
    )
    log.info(
        "market data ready",
        extra={
            "symbols": len(md.symbols),
            "bars": len(md.index),
            "start": str(md.index[0].date()),
            "end": str(md.index[-1].date()),
        },
    )
    return md


@dataclass(frozen=True)
class PipelineResult:
    market_data: MarketData
    dataset: Dataset
    research: WalkForwardResult
    backtest: BacktestResult


def run_pipeline(cfg: Config, *, use_cache: bool = True) -> PipelineResult:
    md = load_market_data(cfg, use_cache=use_cache)
    dataset = build_dataset(md, cfg)
    research = walk_forward(dataset, cfg)
    result = run_backtest(cfg, md, research.predictions)
    return PipelineResult(md, dataset, research, result)
