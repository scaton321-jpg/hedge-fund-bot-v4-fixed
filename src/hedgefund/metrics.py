"""Performance and risk statistics.

Every function tolerates short, empty, or degenerate inputs by returning NaN
rather than raising or - worse - returning a flattering number. A Sharpe ratio
computed from four observations is not a Sharpe ratio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_OBSERVATIONS = 20


def to_returns(equity: pd.Series) -> pd.Series:
    return equity.astype("float64").pct_change(fill_method=None).dropna()


def total_return(equity: pd.Series) -> float:
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return float("nan")
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    if len(equity) < 2 or equity.iloc[0] <= 0 or equity.iloc[-1] <= 0:
        return float("nan")
    years = (len(equity) - 1) / periods_per_year
    if years <= 0:
        return float("nan")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)


def annual_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    if len(returns) < MIN_OBSERVATIONS:
        return float("nan")
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series, periods_per_year: int = 252, risk_free: float = 0.0
) -> float:
    if len(returns) < MIN_OBSERVATIONS:
        return float("nan")
    excess = returns - risk_free / periods_per_year
    sigma = excess.std(ddof=1)
    if sigma == 0 or not np.isfinite(sigma):
        return float("nan")
    return float(excess.mean() / sigma * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series, periods_per_year: int = 252, risk_free: float = 0.0
) -> float:
    if len(returns) < MIN_OBSERVATIONS:
        return float("nan")
    excess = returns - risk_free / periods_per_year
    downside = excess[excess < 0]
    if len(downside) < 2:
        return float("nan")
    dd = np.sqrt((downside**2).mean())
    if dd == 0 or not np.isfinite(dd):
        return float("nan")
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def drawdown_series(equity: pd.Series) -> pd.Series:
    running_peak = equity.cummax()
    return equity / running_peak - 1.0


def max_drawdown(equity: pd.Series) -> float:
    if len(equity) < 2:
        return float("nan")
    return float(drawdown_series(equity).min())


def calmar_ratio(equity: pd.Series, periods_per_year: int = 252) -> float:
    mdd = max_drawdown(equity)
    growth = cagr(equity, periods_per_year)
    if not np.isfinite(mdd) or mdd == 0 or not np.isfinite(growth):
        return float("nan")
    return float(growth / abs(mdd))


def value_at_risk(returns: pd.Series, level: float = 0.95) -> float:
    if len(returns) < MIN_OBSERVATIONS:
        return float("nan")
    return float(returns.quantile(1.0 - level))


def conditional_value_at_risk(returns: pd.Series, level: float = 0.95) -> float:
    var = value_at_risk(returns, level)
    if not np.isfinite(var):
        return float("nan")
    tail = returns[returns <= var]
    return float(tail.mean()) if len(tail) else float("nan")


def turnover(weights: pd.DataFrame, periods_per_year: int = 252) -> float:
    """Annualised one-way turnover as a multiple of book value."""
    if weights is None or len(weights) < 2:
        return float("nan")
    # min_count=1 keeps the undefined first diff as NaN. Without it pandas sums
    # an all-NaN row to 0.0 and a spurious zero-turnover period dilutes the mean.
    changes = weights.fillna(0.0).diff().abs().sum(axis=1, min_count=1).dropna()
    if changes.empty:
        return float("nan")
    return float(changes.mean() * periods_per_year / 2.0)


def summary(
    equity: pd.Series,
    weights: pd.DataFrame | None = None,
    *,
    periods_per_year: int = 252,
    risk_free: float = 0.0,
) -> dict[str, float]:
    equity = equity.dropna().astype("float64")
    returns = to_returns(equity)
    out: dict[str, float] = {
        "start_equity": float(equity.iloc[0]) if len(equity) else float("nan"),
        "end_equity": float(equity.iloc[-1]) if len(equity) else float("nan"),
        "total_return": total_return(equity),
        "cagr": cagr(equity, periods_per_year),
        "ann_volatility": annual_volatility(returns, periods_per_year),
        "sharpe": sharpe_ratio(returns, periods_per_year, risk_free),
        "sortino": sortino_ratio(returns, periods_per_year, risk_free),
        "max_drawdown": max_drawdown(equity),
        "calmar": calmar_ratio(equity, periods_per_year),
        "hit_rate": float((returns > 0).mean()) if len(returns) else float("nan"),
        "best_day": float(returns.max()) if len(returns) else float("nan"),
        "worst_day": float(returns.min()) if len(returns) else float("nan"),
        "var_95": value_at_risk(returns),
        "cvar_95": conditional_value_at_risk(returns),
        "n_periods": float(len(equity)),
    }
    if weights is not None and not weights.empty:
        out["turnover"] = turnover(weights, periods_per_year)
        out["avg_gross"] = float(weights.abs().sum(axis=1).mean())
        out["avg_net"] = float(weights.sum(axis=1).mean())
        out["max_gross"] = float(weights.abs().sum(axis=1).max())
    return out


def format_summary(stats: dict[str, float]) -> str:
    percent = {
        "total_return", "cagr", "ann_volatility", "max_drawdown", "hit_rate",
        "best_day", "worst_day", "var_95", "cvar_95",
    }
    money = {"start_equity", "end_equity"}
    lines = []
    for key, value in stats.items():
        if not np.isfinite(value):
            rendered = "n/a"
        elif key in percent:
            rendered = f"{value:>12.2%}"
        elif key in money:
            rendered = f"{value:>12,.0f}"
        else:
            rendered = f"{value:>12.2f}"
        lines.append(f"  {key:<16} {rendered}")
    return "\n".join(lines)
