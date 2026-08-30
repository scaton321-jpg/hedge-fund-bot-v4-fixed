"""Command-line entry point.

    hedgefund backtest  --config config/default.yaml --out runs/latest
    hedgefund research  --config config/default.yaml
    hedgefund signals   --config config/default.yaml
    hedgefund validate-config --config config/default.yaml

Exit codes: 0 success, 1 risk halt, 2 configuration or data problem,
3 interrupted, 70 unexpected internal error.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from dataclasses import dataclass
from pathlib import Path
from types import FrameType

import numpy as np
import pandas as pd

from . import __version__
from .config import Config
from .errors import ConfigError, DataError, HedgeFundError, RiskLimitBreached
from .features import TIME_LEVEL
from .logging_utils import RUN_ID, get_logger, setup_logging
from .pipeline import load_market_data, run_pipeline
from .portfolio import PortfolioConstructor, weights_to_shares
from .research import build_dataset, daily_information_coefficient, walk_forward

log = get_logger(__name__)

EXIT_OK = 0
EXIT_RISK_HALT = 1
EXIT_BAD_INPUT = 2
EXIT_INTERRUPTED = 3
EXIT_INTERNAL = 70


@dataclass
class _Shutdown:
    requested: bool = False

    def request(self, signum: int, frame: FrameType | None) -> None:
        self.requested = True
        log.warning("shutdown requested", extra={"signal": signum})


SHUTDOWN = _Shutdown()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hedgefund",
        description="Systematic trading bot: leakage-safe research and guarded execution.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-c", "--config", default=None, help="path to a YAML config file")
    parser.add_argument("--log-level", default=None, help="DEBUG, INFO, WARNING, ERROR")
    parser.add_argument(
        "--plain-logs", action="store_true", help="human-readable logs instead of JSON"
    )
    parser.add_argument("--no-cache", action="store_true", help="bypass the on-disk bar cache")

    sub = parser.add_subparsers(dest="command", required=True)

    backtest = sub.add_parser("backtest", help="run research then the backtest")
    backtest.add_argument("--out", default=None, help="directory to write artifacts to")

    sub.add_parser("research", help="walk-forward only: fold table and information coefficient")

    signals = sub.add_parser("signals", help="target book for the most recent bar")
    signals.add_argument(
        "--equity", type=float, default=None, help="account equity to size against"
    )

    sub.add_parser("validate-config", help="load and print the effective configuration")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    signal.signal(signal.SIGINT, SHUTDOWN.request)
    signal.signal(signal.SIGTERM, SHUTDOWN.request)

    try:
        cfg = Config.load(args.config)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT

    setup_logging(
        args.log_level or cfg.logging.level,
        json_format=cfg.logging.json and not args.plain_logs,
    )
    log.info("starting", extra={"command": args.command, "version": __version__})

    try:
        handler = {
            "backtest": _cmd_backtest,
            "research": _cmd_research,
            "signals": _cmd_signals,
            "validate-config": _cmd_validate,
        }[args.command]
        return handler(cfg, args)
    except RiskLimitBreached as exc:
        print(f"risk limit breached: {exc}", file=sys.stderr)
        return EXIT_RISK_HALT
    except (ConfigError, DataError) as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return EXIT_BAD_INPUT
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_INTERRUPTED
    except HedgeFundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INTERNAL
    except Exception:
        log.exception("unhandled exception")
        return EXIT_INTERNAL


# -- commands -------------------------------------------------------------
def _cmd_validate(cfg: Config, args: argparse.Namespace) -> int:
    print(json.dumps(cfg.to_dict(), indent=2, sort_keys=True, default=str))
    print("\nconfiguration is valid", file=sys.stderr)
    return EXIT_OK


def _cmd_research(cfg: Config, args: argparse.Namespace) -> int:
    md = load_market_data(cfg, use_cache=not args.no_cache)
    dataset = build_dataset(md, cfg)
    result = walk_forward(dataset, cfg)

    print(f"\nrun {RUN_ID}  |  {len(dataset)} samples  |  {len(md.symbols)} symbols\n")
    print("folds")
    print(_render(result.fold_summary))
    print("\nout-of-sample scores by fold")
    print(_render(result.fold_ic, floats=4))

    ic = daily_information_coefficient(result.predictions, dataset.y)
    if len(ic) > 1:
        t_stat = ic.mean() / ic.std() * np.sqrt(len(ic))
        print(
            f"\ndaily rank IC: mean {ic.mean():.4f}  std {ic.std():.4f}  "
            f"t-stat {t_stat:.2f}  n={len(ic)}"
        )
    if result.coefficients is not None:
        print("\nmean model coefficients")
        print(_render(result.coefficients.mean().to_frame("coef"), floats=5))
    return EXIT_OK


def _cmd_backtest(cfg: Config, args: argparse.Namespace) -> int:
    outcome = run_pipeline(cfg, use_cache=not args.no_cache)
    research, result = outcome.research, outcome.backtest

    md = outcome.market_data
    print(f"\nrun {RUN_ID}  |  {len(md.index)} bars  |  {len(md.symbols)} symbols")
    print(f"\nwalk-forward: {len(research.fold_summary)} folds, "
          f"mean fold IC {research.mean_ic:.4f}")
    print("\nbacktest (out-of-sample only)")
    print(result.describe())
    print("\nexecution")
    for key, value in result.execution_stats.items():
        print(f"  {key:<22} {value}")

    if args.out:
        _write_artifacts(Path(args.out), outcome)
        print(f"\nartifacts written to {args.out}")

    return EXIT_RISK_HALT if result.halted else EXIT_OK


def _cmd_signals(cfg: Config, args: argparse.Namespace) -> int:
    """Target book for the latest bar, sized but *not* sent anywhere."""
    md = load_market_data(cfg, use_cache=not args.no_cache)
    dataset = build_dataset(md, cfg)
    result = walk_forward(dataset, cfg)

    usable = result.predictions.dropna()
    if usable.empty:
        print("no out-of-sample predictions available", file=sys.stderr)
        return EXIT_BAD_INPUT

    as_of = usable.index.get_level_values(TIME_LEVEL).max()
    scores = usable.xs(as_of, level=TIME_LEVEL).reindex(md.symbols)

    constructor = PortfolioConstructor(
        cfg.portfolio, trading_days_per_year=cfg.backtest.trading_days_per_year
    )
    returns = md.returns().loc[:as_of].iloc[:-1]
    weights = constructor.target_weights(scores, returns)

    equity = args.equity if args.equity is not None else cfg.backtest.initial_capital
    prices = md.close.loc[as_of]
    shares = weights_to_shares(weights, prices, equity)

    book = pd.DataFrame(
        {
            "score": scores.round(6),
            "weight": weights.round(4),
            "price": prices.round(2),
            "shares": shares,
            "notional": (shares * prices).round(0),
        }
    ).sort_values("weight", ascending=False)

    print(f"\ntarget book as of {as_of.date()}  (equity {equity:,.0f})")
    print(_render(book, floats=4))
    print(
        f"\ngross {weights.abs().sum():.3f}  net {weights.sum():+.3f}  "
        f"largest {weights.abs().max():.3f}"
    )
    print(
        "\nThese are targets only - nothing was sent to a broker. "
        f"execution.mode={cfg.execution.mode}, allow_live={cfg.execution.allow_live}.",
        file=sys.stderr,
    )
    return EXIT_OK


# -- output helpers -------------------------------------------------------
def _render(frame: pd.DataFrame, floats: int = 2) -> str:
    with pd.option_context("display.width", 140, "display.max_columns", 40):
        return frame.to_string(float_format=lambda v: f"{v:,.{floats}f}")


def _write_artifacts(out: Path, outcome) -> None:
    out.mkdir(parents=True, exist_ok=True)
    result = outcome.backtest
    result.equity.to_csv(out / "equity.csv")
    result.weights.to_csv(out / "weights.csv")
    result.fills.to_csv(out / "fills.csv")
    outcome.research.fold_summary.to_csv(out / "folds.csv")
    outcome.research.fold_ic.to_csv(out / "fold_scores.csv")
    payload = {
        "run_id": RUN_ID,
        "version": __version__,
        "metrics": {k: (None if not np.isfinite(v) else v) for k, v in result.stats.items()},
        "execution": result.execution_stats,
        "halted": result.halted,
        "halt_reason": result.halt_reason,
        "mean_fold_ic": outcome.research.mean_ic,
    }
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
