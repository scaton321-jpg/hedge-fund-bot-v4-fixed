"""Load bars from ``{csv_dir}/{SYMBOL}.csv``.

Expected columns (case-insensitive): a date/timestamp column plus
open, high, low, close, volume. An ``adj_close`` column, if present, is used to
back-adjust OHLC so splits and dividends do not show up as fake returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from ..errors import DataUnavailableError, DataValidationError
from ..logging_utils import get_logger
from .base import validate_bars

log = get_logger(__name__)

_DATE_CANDIDATES = ("timestamp", "date", "datetime", "time")


@dataclass
class CsvProvider:
    directory: str = "data"
    max_missing_frac: float = 0.02

    def path_for(self, symbol: str) -> Path:
        return Path(self.directory) / f"{symbol}.csv"

    def fetch(
        self, symbols: Iterable[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        for symbol in symbols:
            path = self.path_for(symbol)
            if not path.is_file():
                raise DataUnavailableError(f"{symbol}: no such file {path}")
            try:
                raw = pd.read_csv(path)
            except (OSError, pd.errors.ParserError) as exc:
                raise DataUnavailableError(f"{symbol}: could not read {path}: {exc}") from exc
            out[symbol] = self._normalise(raw, symbol).loc[start:end]
            if out[symbol].empty:
                raise DataUnavailableError(
                    f"{symbol}: no bars in requested range {start}..{end}"
                )
        return out

    def _normalise(self, raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
        frame = raw.copy()
        frame.columns = [str(c).strip().lower().replace(" ", "_") for c in frame.columns]

        date_col = next((c for c in _DATE_CANDIDATES if c in frame.columns), None)
        if date_col is None:
            raise DataValidationError(
                f"{symbol}: no date column; expected one of {_DATE_CANDIDATES}"
            )
        frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
        if frame[date_col].isna().any():
            bad = int(frame[date_col].isna().sum())
            raise DataValidationError(f"{symbol}: {bad} row(s) have an unparseable date")
        frame = frame.set_index(date_col).sort_index()

        if "adj_close" in frame.columns and "close" in frame.columns:
            frame = self._back_adjust(frame, symbol)

        return validate_bars(frame, symbol, max_missing_frac=self.max_missing_frac)

    def _back_adjust(self, frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
        close = pd.to_numeric(frame["close"], errors="coerce")
        adj = pd.to_numeric(frame["adj_close"], errors="coerce")
        ratio = (adj / close).replace([float("inf"), float("-inf")], pd.NA)
        if ratio.isna().all():
            log.warning("adj_close unusable; ignoring", extra={"symbol": symbol})
            return frame
        ratio = ratio.ffill().bfill()
        adjusted = frame.copy()
        for col in ("open", "high", "low", "close"):
            if col in adjusted.columns:
                adjusted[col] = pd.to_numeric(adjusted[col], errors="coerce") * ratio
        if "volume" in adjusted.columns:
            # Volume moves inversely to the price adjustment.
            adjusted["volume"] = pd.to_numeric(adjusted["volume"], errors="coerce") / ratio
        log.info("applied split/dividend back-adjustment", extra={"symbol": symbol})
        return adjusted
