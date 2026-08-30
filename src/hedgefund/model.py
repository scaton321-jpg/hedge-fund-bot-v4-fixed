"""Alpha model wrapper around scikit-learn.

Thin on purpose. The interesting decisions live in :mod:`hedgefund.features`
and :mod:`hedgefund.validation`; what this class adds is the discipline that
keeps a fitted model honest in production:

* scaling is *inside* the pipeline, so it is refitted per fold and never sees
  test-fold statistics;
* the exact feature columns seen at fit time are recorded, and prediction
  refuses a frame whose columns differ or are reordered;
* rows with missing features get a NaN prediction rather than an imputed
  guess, so a data outage shows up as "no signal", not as a spurious position.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ModelConfig
from .errors import ModelError
from .logging_utils import get_logger

log = get_logger(__name__)


def build_estimator(cfg: ModelConfig) -> BaseEstimator:
    if cfg.kind == "ridge":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", Ridge(alpha=cfg.alpha, random_state=cfg.random_state)),
            ]
        )
    if cfg.kind == "gbm":
        return HistGradientBoostingRegressor(
            max_iter=cfg.max_iter,
            max_depth=cfg.max_depth,
            learning_rate=cfg.learning_rate,
            random_state=cfg.random_state,
        )
    raise ModelError(f"unsupported model kind: {cfg.kind!r}")


@dataclass
class AlphaModel:
    cfg: ModelConfig
    estimator: BaseEstimator | None = field(default=None, init=False)
    feature_names: list[str] | None = field(default=None, init=False)
    n_train_rows: int = field(default=0, init=False)

    @property
    def is_fitted(self) -> bool:
        return self.estimator is not None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "AlphaModel":
        if X.empty:
            raise ModelError("cannot fit on an empty feature matrix")
        if not X.index.equals(y.index):
            raise ModelError("X and y must share an index")

        usable = X.notna().all(axis=1) & y.notna() & np.isfinite(y.to_numpy())
        X_fit, y_fit = X[usable], y[usable]
        if len(X_fit) < max(30, X.shape[1] * 5):
            raise ModelError(
                f"only {len(X_fit)} usable training rows for {X.shape[1]} features; "
                "refusing to fit an under-determined model"
            )
        if float(y_fit.std()) == 0.0:
            raise ModelError("target has zero variance")

        estimator = build_estimator(self.cfg)
        estimator.fit(X_fit.to_numpy(dtype="float64"), y_fit.to_numpy(dtype="float64"))

        self.estimator = estimator
        self.feature_names = list(X.columns)
        self.n_train_rows = int(len(X_fit))
        log.info(
            "model fitted",
            extra={
                "kind": self.cfg.kind,
                "rows": self.n_train_rows,
                "features": len(self.feature_names),
                "dropped_rows": int(len(X) - len(X_fit)),
            },
        )
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.estimator is None or self.feature_names is None:
            raise ModelError("model is not fitted")
        if list(X.columns) != self.feature_names:
            raise ModelError(
                "feature columns changed since fit: "
                f"expected {self.feature_names}, got {list(X.columns)}"
            )

        out = pd.Series(np.nan, index=X.index, name="prediction", dtype="float64")
        complete = X.notna().all(axis=1)
        if not complete.any():
            log.warning("no complete feature rows; returning all-NaN predictions")
            return out

        preds = self.estimator.predict(X[complete].to_numpy(dtype="float64"))
        out.loc[complete] = preds
        if not np.isfinite(preds).all():
            raise ModelError("model produced non-finite predictions")
        return out

    def coefficients(self) -> pd.Series | None:
        """Linear coefficients, when the estimator exposes them."""
        if self.estimator is None or self.feature_names is None:
            return None
        model: Any = (
            self.estimator.named_steps["model"]
            if isinstance(self.estimator, Pipeline)
            else self.estimator
        )
        coef = getattr(model, "coef_", None)
        if coef is None:
            return None
        return pd.Series(np.ravel(coef), index=self.feature_names, name="coef")
