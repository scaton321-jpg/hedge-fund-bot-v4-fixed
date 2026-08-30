"""Event-driven backtester.

The event ordering is the whole point, so it is written out explicitly. For
each bar *t*:

1. execute orders that were queued at *t-1*, at bar *t*'s **open**;
2. mark the book to bar *t*'s **close**;
3. run risk checks on that equity mark;
4. build new target weights from information available at *t*'s close, and
   queue the resulting orders for *t+1*.

A signal computed from the close of *t* can therefore only ever be filled at
the open of *t+1*. There is no code path that lets a decision and its own fill
share a bar, which is the single most common way a backtest invents returns
that were never available.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .data.base import MarketData
from .errors import ExecutionError
from .execution import Order, PaperBroker
from .features import SYMBOL_LEVEL, TIME_LEVEL
from .logging_utils import RUN_ID, get_logger
from .metrics import summary, to_returns
from .portfolio import PortfolioConstructor, apply_min_trade, weights_to_shares
from .risk import RiskEngine

log = get_logger(__name__)


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    weights: pd.DataFrame
    fills: pd.DataFrame
    stats: dict[str, float]
    execution_stats: dict[str, object]
    halted: bool = False
    halt_reason: str = ""
    n_rebalances: int = 0
    active_start: pd.Timestamp | None = None
    """First bar the strategy actually held risk on.

    ``stats`` are computed from here, not from the first bar of data. Warmup and
    pre-out-of-sample bars are flat by construction, and averaging them into the
    volatility, hit rate and turnover understates every one of them.
    """

    def describe(self) -> str:
        from .metrics import format_summary

        lines = [format_summary(self.stats)]
        if self.active_start is not None:
            lines.append(f"  {'traded_from':<16} {str(self.active_start.date()):>12}")
        lines.append(f"  {'rebalances':<16} {self.n_rebalances:>12d}")
        lines.append(f"  {'fills':<16} {len(self.fills):>12d}")
        if self.halted:
            lines.append(f"  {'HALTED':<16} {self.halt_reason}")
        return "\n".join(lines)


@dataclass
class Backtester:
    cfg: Config
    md: MarketData
    predictions: pd.Series
    """Out-of-sample predictions indexed by (timestamp, symbol)."""

    session_id: str = field(default=RUN_ID)

    def run(self) -> BacktestResult:
        cfg = self.cfg
        index = self.md.index
        opens = self.md.field("open")
        closes = self.md.close
        volumes = self.md.field("volume")
        returns_panel = self.md.returns()
        symbols = self.md.symbols

        broker = PaperBroker(
            cfg.execution,
            starting_cash=cfg.backtest.initial_capital,
            max_leverage=cfg.risk.max_leverage,
        )
        risk = RiskEngine(cfg.risk)
        risk.reset(cfg.backtest.initial_capital)
        constructor = PortfolioConstructor(
            cfg.portfolio, trading_days_per_year=cfg.backtest.trading_days_per_year
        )

        prediction_bars = self._prediction_bars()

        equity_curve: dict[pd.Timestamp, float] = {}
        weight_history: dict[pd.Timestamp, pd.Series] = {}
        pending: list[Order] = []
        prev_equity: float | None = None
        n_rebalances = 0
        flattened = False

        for i, ts in enumerate(index):
            open_row = opens.loc[ts]
            close_row = closes.loc[ts]
            volume_row = volumes.loc[ts]

            # 1. yesterday's decisions fill at today's open
            if pending:
                self._execute(broker, pending, open_row, volume_row, close_row, ts)
                pending = []

            # 2. mark to today's close
            equity = broker.equity(close_row)
            current_weights = broker.weights(close_row)
            equity_curve[ts] = equity
            weight_history[ts] = current_weights

            # 3. risk
            risk.observe(equity)
            decision = risk.check(
                equity=equity, prev_equity=prev_equity, weights=current_weights
            )
            prev_equity = equity

            if not decision.allowed:
                if not flattened and broker.positions():
                    log.critical(
                        "flattening book after risk breach",
                        extra={"reason": decision.reason, "timestamp": str(ts)},
                    )
                    pending = self._flatten_orders(broker, ts)
                    flattened = True
                continue

            # 4. today's close -> tomorrow's open
            if i + 1 >= len(index):
                break  # nothing left to execute into
            if i < cfg.backtest.warmup_bars:
                continue
            if i % cfg.backtest.rebalance_every != 0:
                continue
            if ts not in prediction_bars:
                continue

            scores = self._scores_at(ts, symbols)
            if scores is None:
                continue

            target = constructor.target_weights(
                scores, returns_panel.loc[:ts].iloc[:-1]
            )
            target = apply_min_trade(target, current_weights, cfg.portfolio.min_trade)

            target_shares = weights_to_shares(target, close_row, equity)
            pending = self._orders_for(broker, target_shares, ts)
            if pending:
                n_rebalances += 1

        equity = pd.Series(equity_curve, name="equity", dtype="float64").sort_index()
        weights = pd.DataFrame(weight_history).T.sort_index()
        weights.index.name = TIME_LEVEL

        fills = self._fills_frame(broker)
        active_start = fills.index.min() if len(fills) else None
        active_equity = equity if active_start is None else equity.loc[active_start:]
        active_weights = weights if active_start is None else weights.loc[active_start:]

        result = BacktestResult(
            equity=equity,
            returns=to_returns(equity),
            weights=weights,
            fills=fills,
            stats=summary(
                active_equity,
                active_weights,
                periods_per_year=cfg.backtest.trading_days_per_year,
            ),
            execution_stats=broker.stats.as_dict(),
            halted=risk.halted,
            halt_reason=risk.halt_reason,
            n_rebalances=n_rebalances,
            active_start=active_start,
        )
        log.info(
            "backtest complete",
            extra={
                "bars": len(equity),
                "rebalances": n_rebalances,
                "sharpe": round(result.stats.get("sharpe", float("nan")), 3),
                "max_drawdown": round(result.stats.get("max_drawdown", float("nan")), 4),
                "halted": risk.halted,
            },
        )
        return result

    # -- helpers ----------------------------------------------------------
    def _prediction_bars(self) -> set[pd.Timestamp]:
        usable = self.predictions.dropna()
        if usable.empty:
            log.warning("no out-of-sample predictions; the backtest will not trade")
            return set()
        return set(usable.index.get_level_values(TIME_LEVEL).unique())

    def _scores_at(self, ts: pd.Timestamp, symbols: list[str]) -> pd.Series | None:
        try:
            row = self.predictions.xs(ts, level=TIME_LEVEL)
        except KeyError:
            return None
        scores = row.reindex(symbols).astype("float64")
        if scores.notna().sum() < 2:
            return None
        return scores

    def _orders_for(
        self, broker: PaperBroker, target_shares: pd.Series, ts: pd.Timestamp
    ) -> list[Order]:
        orders: list[Order] = []
        held = set(broker.positions()) | set(target_shares.index)
        for symbol in sorted(held):
            target = int(target_shares.get(symbol, 0))
            delta = target - broker.position(symbol)
            order = Order.from_delta(symbol, delta, ts, self.session_id)
            if order is not None:
                orders.append(order)
        return orders

    def _flatten_orders(self, broker: PaperBroker, ts: pd.Timestamp) -> list[Order]:
        orders: list[Order] = []
        for symbol, quantity in sorted(broker.positions().items()):
            order = Order.from_delta(symbol, -quantity, ts, f"{self.session_id}-flat")
            if order is not None:
                orders.append(order)
        return orders

    def _execute(
        self,
        broker: PaperBroker,
        orders: list[Order],
        open_row: pd.Series,
        volume_row: pd.Series,
        close_row: pd.Series,
        executed_at: pd.Timestamp,
    ) -> None:
        # Sells first: they release cash and capacity for the buys that follow,
        # which is also how a real execution desk sequences a rebalance.
        for order in sorted(orders, key=lambda o: (o.side.value != "sell", o.symbol)):
            price = open_row.get(order.symbol)
            try:
                broker.submit(
                    order,
                    price=float(price) if pd.notna(price) else float("nan"),
                    bar_volume=float(volume_row.get(order.symbol, np.nan)),
                    mark_prices=close_row,
                    executed_at=executed_at,
                )
            except ExecutionError as exc:
                # One rejected name must not abandon the rest of the rebalance.
                log.warning(
                    "order rejected",
                    extra={"symbol": order.symbol, "error": str(exc)},
                )

    def _fills_frame(self, broker: PaperBroker) -> pd.DataFrame:
        rows = [
            {
                "timestamp": f.timestamp,
                "decision_time": f.decision_time,
                "symbol": f.symbol,
                "side": f.side.value,
                "quantity": f.quantity,
                "price": f.price,
                "commission": f.commission,
                "slippage": f.slippage,
            }
            for f in broker.fills
        ]
        if not rows:
            return pd.DataFrame(
                columns=[
                    "timestamp", "decision_time", "symbol", "side", "quantity",
                    "price", "commission", "slippage",
                ]
            )
        return pd.DataFrame(rows).set_index("timestamp").sort_index()


def run_backtest(cfg: Config, md: MarketData, predictions: pd.Series) -> BacktestResult:
    return Backtester(cfg, md, predictions).run()
