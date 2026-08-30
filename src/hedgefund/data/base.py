"""Bar schema, validation, and the panel container the rest of the bot reads.

Bad data is the most common cause of a strategy that looks brilliant and is
not. Everything entering the system is validated here, once, loudly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from ..errors import DataValidationError
from ..logging_utils import get_logger

log = get_logger(__name__)

OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")


@runtime_checkable
class DataProvider(Protocol):
    """Anything that can supply validated OHLCV bars."""

    def fetch(
        self, symbols: Iterable[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:  # pragma: no cover - protocol
        ...


def validate_bars(
    df: pd.DataFrame,
    symbol: str,
    *,
    max_missing_frac: float = 0.02,
    allow_zero_volume: bool = True,
) -> pd.DataFrame:
    """Validate and normalise one symbol's bars.

    Returns a sorted copy with float dtypes. Raises :class:`DataValidationError`
    on anything that would silently corrupt research downstream.
    """
    if df is None or df.empty:
        raise DataValidationError(f"{symbol}: no bars returned")

    frame = df.copy()
    frame.columns = [str(c).strip().lower() for c in frame.columns]

    missing_cols = [c for c in OHLCV_COLUMNS if c not in frame.columns]
    if missing_cols:
        raise DataValidationError(f"{symbol}: missing column(s) {missing_cols}")
    frame = frame.loc[:, list(OHLCV_COLUMNS)]

    if not isinstance(frame.index, pd.DatetimeIndex):
        try:
            frame.index = pd.to_datetime(frame.index, utc=False)
        except (ValueError, TypeError) as exc:
            raise DataValidationError(f"{symbol}: index is not datetime-like") from exc
    frame.index = frame.index.tz_localize(None) if frame.index.tz is not None else frame.index
    frame.index.name = "timestamp"

    if frame.index.hasnans:
        raise DataValidationError(f"{symbol}: index contains NaT")

    dupes = frame.index.duplicated()
    if dupes.any():
        raise DataValidationError(
            f"{symbol}: {int(dupes.sum())} duplicate timestamp(s), first at "
            f"{frame.index[dupes][0]}"
        )

    if not frame.index.is_monotonic_increasing:
        log.warning("bars were unsorted; sorting", extra={"symbol": symbol})
        frame = frame.sort_index()

    for col in OHLCV_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")

    missing_frac = float(frame["close"].isna().mean())
    if missing_frac > max_missing_frac:
        raise DataValidationError(
            f"{symbol}: {missing_frac:.1%} of closes are missing "
            f"(limit {max_missing_frac:.1%})"
        )

    if np.isinf(frame.to_numpy(dtype="float64", na_value=0.0)).any():
        raise DataValidationError(f"{symbol}: contains infinite values")

    price_cols = ["open", "high", "low", "close"]
    prices = frame[price_cols]
    non_positive = (prices <= 0).any(axis=1) & prices.notna().all(axis=1)
    if non_positive.any():
        raise DataValidationError(
            f"{symbol}: non-positive price at {frame.index[non_positive][0]}"
        )

    negative_volume = frame["volume"] < 0
    if negative_volume.any():
        raise DataValidationError(
            f"{symbol}: negative volume at {frame.index[negative_volume][0]}"
        )
    if not allow_zero_volume and (frame["volume"] == 0).any():
        raise DataValidationError(f"{symbol}: zero-volume bar present")

    complete = prices.notna().all(axis=1)
    bad_high = complete & (frame["high"] < frame[["open", "close", "low"]].max(axis=1))
    bad_low = complete & (frame["low"] > frame[["open", "close", "high"]].min(axis=1))
    if bad_high.any():
        raise DataValidationError(
            f"{symbol}: high below open/close/low at {frame.index[bad_high][0]}"
        )
    if bad_low.any():
        raise DataValidationError(
            f"{symbol}: low above open/close/high at {frame.index[bad_low][0]}"
        )

    return frame


@dataclass(frozen=True)
class MarketData:
    """Aligned multi-symbol OHLCV panel.

    ``bars`` maps symbol -> DataFrame, all sharing one index. Gaps are
    forward-filled *within* a symbol, which only ever propagates information
    backwards in time to forwards - never the reverse.
    """

    bars: Mapping[str, pd.DataFrame]

    def __post_init__(self) -> None:
        if not self.bars:
            raise DataValidationError("MarketData requires at least one symbol")
        reference = next(iter(self.bars.values())).index
        for symbol, frame in self.bars.items():
            if not frame.index.equals(reference):
                raise DataValidationError(f"{symbol}: index not aligned with the panel")

    @property
    def symbols(self) -> list[str]:
        return list(self.bars)

    @property
    def index(self) -> pd.DatetimeIndex:
        return next(iter(self.bars.values())).index

    def field(self, name: str) -> pd.DataFrame:
        """Return a (timestamp x symbol) frame for one OHLCV field."""
        if name not in OHLCV_COLUMNS:
            raise KeyError(f"unknown field {name!r}; expected one of {OHLCV_COLUMNS}")
        return pd.DataFrame(
            {symbol: frame[name] for symbol, frame in self.bars.items()},
            index=self.index,
        )

    @property
    def close(self) -> pd.DataFrame:
        return self.field("close")

    def returns(self) -> pd.DataFrame:
        """Simple close-to-close returns. Row *t* spans *t-1* -> *t*."""
        return self.close.pct_change(fill_method=None)

    def slice(self, start=None, end=None) -> "MarketData":
        return MarketData({s: f.loc[start:end] for s, f in self.bars.items()})

    @classmethod
    def from_frames(
        cls,
        frames: Mapping[str, pd.DataFrame],
        *,
        max_missing_frac: float = 0.02,
        max_stale_bars: int = 5,
    ) -> "MarketData":
        """Validate, align on the union index, forward-fill, trim the ragged head.

        ``max_stale_bars`` bounds the forward fill. Unbounded ffill will happily
        carry a delisted name's last print across years of the panel and call it
        data; capping it turns that into a visible hole instead.
        """
        if not frames:
            raise DataValidationError("no symbols supplied")

        validated = {
            symbol: validate_bars(frame, symbol, max_missing_frac=max_missing_frac)
            for symbol, frame in frames.items()
        }

        union = None
        for frame in validated.values():
            union = frame.index if union is None else union.union(frame.index)
        assert union is not None

        aligned: dict[str, pd.DataFrame] = {}
        for symbol, frame in validated.items():
            reindexed = frame.reindex(union).ffill(limit=max_stale_bars)
            reindexed["volume"] = reindexed["volume"].fillna(0.0)
            # A symbol contributes nothing outside its own observed range. Without
            # this, a name that listed in 2023 gets a price in 2021 by virtue of
            # sitting next to another symbol's bar in the union index.
            outside = (union < frame.index.min()) | (union > frame.index.max())
            reindexed.loc[outside, :] = np.nan
            aligned[symbol] = reindexed

        # Leading NaNs exist wherever a symbol started late; drop those rows so
        # no downstream code has to guess what a missing price means.
        complete = pd.concat(
            [frame["close"].notna() for frame in aligned.values()], axis=1
        ).all(axis=1)
        if not complete.any():
            raise DataValidationError(
                "symbols have no overlapping history once gaps longer than "
                f"{max_stale_bars} bars are excluded; check start/end and the universe"
            )
        keep = complete[complete].index
        dropped = len(union) - len(keep)
        if dropped:
            log.info(
                "trimmed ragged history",
                extra={"dropped_bars": int(dropped), "kept_bars": int(len(keep))},
            )
        return cls({symbol: frame.loc[keep] for symbol, frame in aligned.items()})
