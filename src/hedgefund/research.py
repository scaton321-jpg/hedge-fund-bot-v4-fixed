"""The research loop: build a dataset, run purged walk-forward, score it.

Produces *out-of-sample* predictions only. The backtester consumes exactly
these, so no bar is ever traded using a model that had seen it - the split
that guards the research metrics is the same one that guards the P&L.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .data.base import MarketData
from .features import SYMBOL_LEVEL, TIME_LEVEL, build_features
from .labels import build_labels
from .logging_utils import get_logger
from .model import AlphaModel
from .validation import PurgedWalkForward, Split, summarise_splits

log = get_logger(__name__)


@dataclass(frozen=True)
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    known_at: pd.Series

    @property
    def index(self) -> pd.MultiIndex:
        return self.X.index

    def __len__(self) -> int:
        return len(self.X)


def build_dataset(md: MarketData, cfg: Config) -> Dataset:
    features = build_features(md, cfg.features)
    labels = build_labels(md, cfg.labels)

    frame = features.join(labels.y).join(labels.known_at)
    frame = frame.dropna(subset=[*features.columns, "y", "known_at"])
    if frame.empty:
        raise ValueError(
            "no usable rows after aligning features and labels; "
            "check warmup_bars against the longest feature window"
        )
    log.info("dataset built", extra={"rows": int(len(frame))})
    return Dataset(
        X=frame[list(features.columns)],
        y=frame["y"],
        known_at=frame["known_at"],
    )


@dataclass(frozen=True)
class WalkForwardResult:
    predictions: pd.Series
    """Out-of-sample predictions, indexed by (timestamp, symbol)."""

    fold_summary: pd.DataFrame
    fold_ic: pd.DataFrame
    coefficients: pd.DataFrame | None

    @property
    def mean_ic(self) -> float:
        return float(self.fold_ic["ic"].mean())


def walk_forward(dataset: Dataset, cfg: Config) -> WalkForwardResult:
    cv = PurgedWalkForward.from_config(cfg.cv)
    splits = list(cv.split(dataset.index, dataset.known_at))

    predictions = pd.Series(
        np.nan, index=dataset.index, name="prediction", dtype="float64"
    )
    ic_rows: list[dict[str, object]] = []
    coef_rows: dict[int, pd.Series] = {}

    for split in splits:
        model = AlphaModel(cfg.model).fit(
            dataset.X[split.train_mask], dataset.y[split.train_mask]
        )
        fold_pred = model.predict(dataset.X[split.test_mask])
        predictions.loc[split.test_mask[split.test_mask].index] = fold_pred

        coef = model.coefficients()
        if coef is not None:
            coef_rows[split.fold] = coef

        ic_rows.append(_fold_scores(split, fold_pred, dataset.y[split.test_mask]))

    fold_ic = pd.DataFrame(ic_rows).set_index("fold")
    coefficients = pd.DataFrame(coef_rows).T if coef_rows else None

    log.info(
        "walk-forward complete",
        extra={
            "folds": len(splits),
            "oos_rows": int(predictions.notna().sum()),
            "mean_ic": round(float(fold_ic["ic"].mean()), 5),
        },
    )
    return WalkForwardResult(
        predictions=predictions,
        fold_summary=summarise_splits(splits),
        fold_ic=fold_ic,
        coefficients=coefficients,
    )


def _fold_scores(split: Split, pred: pd.Series, truth: pd.Series) -> dict[str, object]:
    both = pd.concat([pred.rename("p"), truth.rename("y")], axis=1).dropna()
    if len(both) < 3:
        ic = hit = float("nan")
    else:
        ic = float(both["p"].corr(both["y"], method="spearman"))
        hit = float((np.sign(both["p"]) == np.sign(both["y"])).mean())
    return {
        "fold": split.fold,
        "test_start": split.test_start,
        "test_end": split.test_end,
        "n": int(len(both)),
        "ic": ic,
        "hit_rate": hit,
    }


def daily_information_coefficient(predictions: pd.Series, y: pd.Series) -> pd.Series:
    """Cross-sectional rank IC per timestamp - the standard alpha health check."""
    frame = pd.concat([predictions.rename("p"), y.rename("y")], axis=1).dropna()
    if frame.empty:
        return pd.Series(dtype="float64", name="ic")

    def _ic(group: pd.DataFrame) -> float:
        if len(group) < 3:
            return float("nan")
        return float(group["p"].corr(group["y"], method="spearman"))

    return (
        frame.groupby(level=TIME_LEVEL, group_keys=False)
        .apply(_ic)
        .rename("ic")
        .dropna()
    )
