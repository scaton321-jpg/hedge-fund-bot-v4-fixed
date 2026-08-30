"""Typed configuration.

Config comes from a YAML file, then environment overrides
(``HEDGEFUND__SECTION__KEY=value``), and is validated before anything runs.
Unknown keys are rejected rather than ignored: silently dropping a typo'd
``max_drawdwon`` is how a bot ends up running with no drawdown limit.
"""

from __future__ import annotations

import dataclasses
import os
import typing
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin

import yaml

from .errors import ConfigError

ENV_PREFIX = "HEDGEFUND__"


@dataclass(frozen=True)
class DataConfig:
    provider: str = "synthetic"          # synthetic | csv
    symbols: list[str] = field(
        default_factory=lambda: ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]
    )
    start: str = "2015-01-01"
    end: str = "2024-12-31"
    csv_dir: str = "data"
    cache_dir: str = "data_cache"
    seed: int = 7                        # synthetic provider only
    max_missing_frac: float = 0.02       # reject a symbol with more gaps than this
    max_stale_bars: int = 5              # longest gap a forward fill may bridge


@dataclass(frozen=True)
class FeatureConfig:
    momentum_windows: list[int] = field(default_factory=lambda: [5, 21, 63, 126])
    vol_window: int = 21
    rsi_window: int = 14
    mean_reversion_window: int = 5
    volume_window: int = 21
    lag: int = 1
    """Bars of delay between the data a feature sees and the bar it is used on.

    ``lag=1`` means the feature vector stamped at bar *t* is built only from
    information known at the close of bar *t-1*. This is the single most
    important knob in the file; see ``features.build_features``.
    """

    cross_sectional_rank: bool = True


@dataclass(frozen=True)
class LabelConfig:
    horizon: int = 5                     # bars ahead the label looks
    kind: str = "forward_return"         # forward_return | forward_return_vol_adj
    winsorize: float = 0.01              # clip label tails, per timestamp


@dataclass(frozen=True)
class ModelConfig:
    kind: str = "ridge"                  # ridge | gbm
    alpha: float = 10.0                  # ridge only
    max_iter: int = 300                  # gbm only
    max_depth: int = 3                   # gbm only
    learning_rate: float = 0.05          # gbm only
    random_state: int = 0


@dataclass(frozen=True)
class CVConfig:
    n_splits: int = 5
    min_train_bars: int = 252
    test_bars: int = 126
    embargo_bars: int = 5
    """Bars dropped from the *end* of train, after purging, to kill serial leakage."""


@dataclass(frozen=True)
class PortfolioConfig:
    max_gross: float = 1.0
    max_net: float = 0.30
    max_weight: float = 0.15
    target_vol: float = 0.10             # annualised
    vol_lookback: int = 63
    vol_floor: float = 0.02
    min_trade: float = 0.005             # skip rebalances smaller than this weight
    long_short: bool = True


@dataclass(frozen=True)
class RiskConfig:
    max_drawdown: float = 0.20
    max_daily_loss: float = 0.05
    max_leverage: float = 1.5
    kill_switch_file: str = "state/KILL"
    halt_on_breach: bool = True


@dataclass(frozen=True)
class ExecutionConfig:
    mode: str = "paper"                  # paper | live
    commission_bps: float = 1.0
    slippage_bps: float = 2.0
    max_participation: float = 0.05      # cap order at this share of bar volume
    allow_live: bool = False
    """Live trading stays off unless this is explicitly flipped *and* mode=live.

    Two independent switches, because one typo should never be enough to start
    sending real orders.
    """


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 10_000_000.0
    rebalance_every: int = 5
    warmup_bars: int = 252
    trading_days_per_year: int = 252


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"
    json: bool = True


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    cv: CVConfig = field(default_factory=CVConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    state_dir: str = "state"

    def __post_init__(self) -> None:
        self.validate()

    # -- validation -------------------------------------------------------
    def validate(self) -> None:
        errs: list[str] = []

        if self.data.provider not in {"synthetic", "csv"}:
            errs.append(f"data.provider must be synthetic|csv, got {self.data.provider!r}")
        if not self.data.symbols:
            errs.append("data.symbols must not be empty")
        if len(set(self.data.symbols)) != len(self.data.symbols):
            errs.append("data.symbols contains duplicates")
        if self.data.max_stale_bars < 0:
            errs.append("data.max_stale_bars must be >= 0")

        if self.features.lag < 1:
            errs.append(
                "features.lag must be >= 1; lag=0 lets a feature see the bar it trades on"
            )
        if any(w < 1 for w in self.features.momentum_windows):
            errs.append("features.momentum_windows must all be >= 1")

        if self.labels.horizon < 1:
            errs.append("labels.horizon must be >= 1")
        if self.labels.kind not in {"forward_return", "forward_return_vol_adj"}:
            errs.append(f"labels.kind unsupported: {self.labels.kind!r}")
        if not 0.0 <= self.labels.winsorize < 0.5:
            errs.append("labels.winsorize must be in [0, 0.5)")

        if self.model.kind not in {"ridge", "gbm"}:
            errs.append(f"model.kind must be ridge|gbm, got {self.model.kind!r}")

        if self.cv.n_splits < 1:
            errs.append("cv.n_splits must be >= 1")
        if self.cv.test_bars < 1 or self.cv.min_train_bars < 1:
            errs.append("cv.test_bars and cv.min_train_bars must be >= 1")
        # The label at time t is only known at t+horizon, so a train sample within
        # `horizon` bars of the test window overlaps it. Purging handles that
        # automatically; the embargo is the extra buffer for serial correlation.
        if self.cv.embargo_bars < 0:
            errs.append("cv.embargo_bars must be >= 0")

        if self.portfolio.max_weight <= 0 or self.portfolio.max_weight > 1:
            errs.append("portfolio.max_weight must be in (0, 1]")
        if self.portfolio.max_gross <= 0:
            errs.append("portfolio.max_gross must be > 0")
        if self.portfolio.max_net < 0:
            errs.append("portfolio.max_net must be >= 0")
        if self.portfolio.max_net > self.portfolio.max_gross:
            errs.append("portfolio.max_net cannot exceed portfolio.max_gross")
        if self.portfolio.max_weight * len(self.data.symbols) < self.portfolio.max_gross:
            errs.append(
                "portfolio.max_weight * n_symbols < max_gross: gross target is unreachable"
            )
        if self.portfolio.target_vol <= 0:
            errs.append("portfolio.target_vol must be > 0")
        if self.portfolio.vol_lookback < 2:
            errs.append("portfolio.vol_lookback must be >= 2")
        if self.portfolio.vol_floor <= 0:
            errs.append("portfolio.vol_floor must be > 0")

        if not 0 < self.risk.max_drawdown <= 1:
            errs.append("risk.max_drawdown must be in (0, 1]")
        if not 0 < self.risk.max_daily_loss <= 1:
            errs.append("risk.max_daily_loss must be in (0, 1]")
        if self.risk.max_leverage < self.portfolio.max_gross:
            errs.append("risk.max_leverage must be >= portfolio.max_gross")

        if self.execution.mode not in {"paper", "live"}:
            errs.append(f"execution.mode must be paper|live, got {self.execution.mode!r}")
        if self.execution.mode == "live" and not self.execution.allow_live:
            errs.append(
                "execution.mode=live requires execution.allow_live=true "
                "(two switches on purpose)"
            )
        if self.execution.commission_bps < 0 or self.execution.slippage_bps < 0:
            errs.append("execution costs must be non-negative")
        if not 0 < self.execution.max_participation <= 1:
            errs.append("execution.max_participation must be in (0, 1]")

        if self.backtest.initial_capital <= 0:
            errs.append("backtest.initial_capital must be > 0")
        if self.backtest.rebalance_every < 1:
            errs.append("backtest.rebalance_every must be >= 1")
        if self.backtest.warmup_bars < max(
            [self.features.vol_window, self.portfolio.vol_lookback, *self.features.momentum_windows]
        ):
            errs.append(
                "backtest.warmup_bars is shorter than the longest lookback window; "
                "early bars would trade on partially-formed features"
            )

        if errs:
            raise ConfigError("invalid configuration:\n  - " + "\n  - ".join(errs))

    # -- constructors -----------------------------------------------------
    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        return _build(cls, raw or {}, path="")

    @classmethod
    def load(cls, path: str | Path | None = None, *, use_env: bool = True) -> "Config":
        raw: dict[str, Any] = {}
        if path is not None:
            p = Path(path)
            if not p.is_file():
                raise ConfigError(f"config file not found: {p}")
            try:
                loaded = yaml.safe_load(p.read_text()) or {}
            except yaml.YAMLError as exc:
                raise ConfigError(f"could not parse {p}: {exc}") from exc
            if not isinstance(loaded, dict):
                raise ConfigError(f"{p} must contain a YAML mapping at the top level")
            raw = loaded
        if use_env:
            raw = _merge(raw, _env_overrides())
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# -- helpers --------------------------------------------------------------
def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _env_overrides() -> dict[str, Any]:
    """Read ``HEDGEFUND__SECTION__KEY`` variables into a nested dict."""
    out: dict[str, Any] = {}
    for env_key, value in os.environ.items():
        if not env_key.startswith(ENV_PREFIX):
            continue
        parts = [p.lower() for p in env_key[len(ENV_PREFIX):].split("__") if p]
        if not parts:
            continue
        cursor = out
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
            if not isinstance(cursor, dict):
                raise ConfigError(f"conflicting env override at {env_key}")
        cursor[parts[-1]] = _parse_scalar(value)
    return out


def _parse_scalar(value: str) -> Any:
    try:
        parsed = yaml.safe_load(value)
    except yaml.YAMLError:
        return value
    return value if parsed is None else parsed


def _build(cls: type, raw: Any, *, path: str) -> Any:
    if not isinstance(raw, dict):
        raise ConfigError(f"{path or 'config'}: expected a mapping, got {type(raw).__name__}")

    known = {f.name: f for f in fields(cls)}
    unknown = set(raw) - set(known)
    if unknown:
        raise ConfigError(
            f"{path or 'config'}: unknown key(s) {sorted(unknown)}; "
            f"valid keys are {sorted(known)}"
        )

    hints = typing.get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, value in raw.items():
        target = hints[name]
        child_path = f"{path}.{name}".lstrip(".")
        if is_dataclass(target):
            kwargs[name] = _build(target, value, path=child_path)
        else:
            kwargs[name] = _coerce(value, target, child_path)
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{path or 'config'}: {exc}") from exc


def _coerce(value: Any, target: Any, path: str) -> Any:
    origin = get_origin(target)
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")
        (item_type,) = get_args(target) or (Any,)
        return [_coerce(v, item_type, f"{path}[{i}]") for i, v in enumerate(value)]
    if target is Any:
        return value
    if target is bool:
        if isinstance(value, bool):
            return value
        raise ConfigError(f"{path}: expected a boolean, got {value!r}")
    if target is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: expected a number, got {value!r}")
        return float(value)
    if target is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected an integer, got {value!r}")
        return int(value)
    if target is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected a string, got {value!r}")
        return value
    return value
