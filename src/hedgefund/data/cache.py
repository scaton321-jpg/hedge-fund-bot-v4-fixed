"""On-disk bar cache.

CSV rather than parquet so the only hard dependency stays pandas. Writes go to
a temp file and are renamed into place, so a crash mid-write can never leave a
half-written cache entry that later reads as valid data.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from ..logging_utils import get_logger
from .base import OHLCV_COLUMNS, DataProvider

log = get_logger(__name__)


@dataclass
class CachingProvider:
    """Wrap a provider with a read-through disk cache."""

    inner: DataProvider
    cache_dir: str = "data_cache"
    enabled: bool = True

    def fetch(
        self, symbols: Iterable[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        symbols = list(symbols)
        if not self.enabled:
            return self.inner.fetch(symbols, start, end)

        root = Path(self.cache_dir)
        root.mkdir(parents=True, exist_ok=True)

        out: dict[str, pd.DataFrame] = {}
        misses: list[str] = []
        for symbol in symbols:
            frame = self._read(root, symbol, start, end)
            if frame is None:
                misses.append(symbol)
            else:
                out[symbol] = frame

        if misses:
            log.info("cache miss", extra={"symbols": ",".join(misses)})
            fetched = self.inner.fetch(misses, start, end)
            for symbol, frame in fetched.items():
                self._write(root, symbol, start, end, frame)
                out[symbol] = frame

        return {symbol: out[symbol] for symbol in symbols if symbol in out}

    def _key(self, symbol: str, start: str, end: str) -> str:
        digest = hashlib.sha256(
            f"{type(self.inner).__name__}|{symbol}|{start}|{end}".encode()
        ).hexdigest()[:16]
        return f"{symbol}_{digest}.csv"

    def _read(self, root: Path, symbol: str, start: str, end: str) -> pd.DataFrame | None:
        path = root / self._key(symbol, start, end)
        if not path.is_file():
            return None
        try:
            frame = pd.read_csv(path, index_col=0, parse_dates=True)
            if frame.empty or not set(OHLCV_COLUMNS).issubset(frame.columns):
                raise ValueError("cache entry is empty or has the wrong columns")
            if not isinstance(frame.index, pd.DatetimeIndex):
                raise ValueError("cache entry index did not parse as datetimes")
            return frame
        except Exception as exc:  # a corrupt entry must never be fatal
            log.warning(
                "discarding unreadable cache entry",
                extra={"path": str(path), "error": repr(exc)},
            )
            path.unlink(missing_ok=True)
            return None

    def _write(
        self, root: Path, symbol: str, start: str, end: str, frame: pd.DataFrame
    ) -> None:
        path = root / self._key(symbol, start, end)
        tmp = path.with_suffix(".csv.tmp")
        try:
            frame.to_csv(tmp)
            os.replace(tmp, path)
        except OSError as exc:
            log.warning(
                "cache write failed; continuing without it",
                extra={"path": str(path), "error": repr(exc)},
            )
            Path(tmp).unlink(missing_ok=True)
