"""Purged, embargoed walk-forward cross-validation.

Plain ``KFold`` on time-series data leaks in two ways at once: it trains on the
future, and - even once you fix that - the last training labels overlap the
start of the test window, because a label stamped at *t* is not observable
until *t + horizon*.

:class:`PurgedWalkForward` handles both:

* **Chronological folds** - training data is always strictly before the test
  window (expanding/anchored window).
* **Purge** - drop training samples whose label realisation time falls on or
  after the first test bar. Driven by the actual ``known_at`` series from
  :mod:`hedgefund.labels`, not by an assumed horizon.
* **Embargo** - drop a further ``embargo_bars`` immediately before the test
  window, because features and labels are serially correlated and adjacency
  alone leaks information even when the windows do not literally overlap.

Reference: López de Prado, *Advances in Financial Machine Learning*, ch. 7.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from .config import CVConfig
from .errors import ConfigError, LeakageError
from .features import TIME_LEVEL
from .logging_utils import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class Split:
    """One fold. Masks are boolean Series aligned to the sample index."""

    fold: int
    train_mask: pd.Series
    test_mask: pd.Series
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_purged: int
    n_embargoed: int

    @property
    def n_train(self) -> int:
        return int(self.train_mask.sum())

    @property
    def n_test(self) -> int:
        return int(self.test_mask.sum())


@dataclass(frozen=True)
class PurgedWalkForward:
    n_splits: int = 5
    min_train_bars: int = 252
    test_bars: int = 126
    embargo_bars: int = 5

    @classmethod
    def from_config(cls, cfg: CVConfig) -> "PurgedWalkForward":
        return cls(
            n_splits=cfg.n_splits,
            min_train_bars=cfg.min_train_bars,
            test_bars=cfg.test_bars,
            embargo_bars=cfg.embargo_bars,
        )

    def required_bars(self) -> int:
        return self.min_train_bars + self.n_splits * self.test_bars

    def split(
        self, index: pd.MultiIndex, known_at: pd.Series
    ) -> Iterator[Split]:
        """Yield folds for a (timestamp, symbol) sample index.

        ``known_at`` must be aligned to ``index`` and give the timestamp at
        which each sample's label became observable.
        """
        if not isinstance(index, pd.MultiIndex) or TIME_LEVEL not in index.names:
            raise ValueError(f"index must be a MultiIndex containing {TIME_LEVEL!r}")
        if not known_at.index.equals(index):
            raise ValueError("known_at must be aligned to the sample index")

        timestamps = index.get_level_values(TIME_LEVEL)
        bars = pd.DatetimeIndex(timestamps.unique()).sort_values()
        n_bars = len(bars)

        if n_bars < self.required_bars():
            raise ConfigError(
                f"need at least {self.required_bars()} bars for "
                f"{self.n_splits} folds (min_train_bars={self.min_train_bars}, "
                f"test_bars={self.test_bars}) but only {n_bars} are available; "
                "shorten the folds or lengthen the history"
            )

        sample_time = pd.Series(timestamps, index=index, name=TIME_LEVEL)
        known = pd.Series(pd.to_datetime(known_at.to_numpy()), index=index)

        for fold in range(self.n_splits):
            test_start_pos = self.min_train_bars + fold * self.test_bars
            test_end_pos = test_start_pos + self.test_bars
            test_start = bars[test_start_pos]
            test_end = bars[test_end_pos - 1]

            test_mask = (sample_time >= test_start) & (sample_time <= test_end)

            before_test = sample_time < test_start

            # Purge: a training label must have been fully observable before the
            # test window opens. `known_at` is NaT for samples whose label never
            # realised (end of history) - those are unusable, so drop them too.
            realised = known.notna()
            purged = before_test & (~realised | (known >= test_start))

            # Embargo: require the label to be observable a further
            # `embargo_bars` bars *before* the test window, not merely before
            # it. Purge removes literal overlap; the embargo is the buffer for
            # serial correlation, so the two compose instead of one masking
            # the other.
            embargo_pos = max(0, test_start_pos - self.embargo_bars)
            embargo_start = bars[embargo_pos]
            embargoed = before_test & ~purged & (known >= embargo_start)

            train_mask = before_test & ~purged & ~embargoed

            split = Split(
                fold=fold,
                train_mask=train_mask,
                test_mask=test_mask,
                test_start=test_start,
                test_end=test_end,
                n_purged=int(purged.sum()),
                n_embargoed=int(embargoed.sum()),
            )
            verify_split(split, known)
            log.info(
                "fold prepared",
                extra={
                    "fold": fold,
                    "train": split.n_train,
                    "test": split.n_test,
                    "purged": split.n_purged,
                    "embargoed": split.n_embargoed,
                    "test_start": str(test_start.date()),
                    "test_end": str(test_end.date()),
                },
            )
            yield split


def verify_split(split: Split, known_at: pd.Series) -> None:
    """Fail loudly if a fold leaks. Cheap, and run on every fold."""
    if split.n_train == 0:
        raise LeakageError(f"fold {split.fold}: no training samples survived purging")
    if split.n_test == 0:
        raise LeakageError(f"fold {split.fold}: empty test window")

    overlap = split.train_mask & split.test_mask
    if overlap.any():
        raise LeakageError(
            f"fold {split.fold}: {int(overlap.sum())} samples are in both train and test"
        )

    train_known = known_at[split.train_mask]
    if train_known.isna().any():
        raise LeakageError(f"fold {split.fold}: training sample with unrealised label")
    if (train_known >= split.test_start).any():
        offending = int((train_known >= split.test_start).sum())
        raise LeakageError(
            f"fold {split.fold}: {offending} training label(s) realise on or after "
            f"{split.test_start.date()}, inside the test window"
        )

    train_times = split.train_mask[split.train_mask].index.get_level_values(TIME_LEVEL)
    if len(train_times) and train_times.max() >= split.test_start:
        raise LeakageError(
            f"fold {split.fold}: training sample dated on/after the test start"
        )


def summarise_splits(splits: list[Split]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "fold": s.fold,
                "train": s.n_train,
                "test": s.n_test,
                "purged": s.n_purged,
                "embargoed": s.n_embargoed,
                "test_start": s.test_start,
                "test_end": s.test_end,
            }
            for s in splits
        ]
    ).set_index("fold")
