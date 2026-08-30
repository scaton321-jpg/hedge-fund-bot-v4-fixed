# =============================================================================
#  MY TRADING BOT - all-in-one edition (v6.8)
# =============================================================================
#  HOW TO USE (no command line needed):
#    1. Put your stocks in the MY_STOCKS list just below.
#    2. Double-click this file (Windows: works directly if Python is
#       installed from python.org; Mac: see the note at the bottom).
#    3. Pick an option from the menu.
#
#  First run auto-installs any missing Python packages (needs internet).
#
#  Engine: enterprise bot v4.2 (portfolio + scanner strategies, HRP
#  allocation, Ledoit-Wolf covariance, adaptive signal weighting, walk-forward
#  validation, Interactive Brokers live trading) PLUS the Gaussian HMM
#  (Baum-Welch) regime model blended into the regime detector (v5.0).
#
#  DISCLAIMER: Educational software. Not financial advice. Backtests do not
#  predict future results. Paper-trade extensively before using real money.
#
#  ---------------------------------------------------------------------------
#  WHAT CHANGED IN v6.8
#
#  Four correctness fixes (the first one changes what your numbers MEAN):
#   1. The scanner backtest was reporting performance GROSS of commission
#      and slippage. Costs were computed into a variable that was never
#      read, so raising slippage to 5% per side changed nothing on screen.
#      They now hit the daily return. Expect lower - and real - numbers
#      than v6.7 printed for the same data.
#   2. The signal cache was keyed on (date, rows, columns) with no symbol
#      identity, so switching to a different list of the same length in one
#      session silently served the previous list's scores.
#   3. The live time stop counted CALENDAR days while the backtest counted
#      TRADING days, cutting live trades about a third earlier than tested.
#   4. Portfolio live mode sent bare market orders, bypassing the
#      marketable-limit protection the scanner already used.
#
#  Five changes aimed at trade quality (all switchable in Config):
#   - Stops and targets scale with each symbol's ATR instead of a flat
#     5%/10%. A fixed 5% stop is ~5 sigma on a quiet stock and ~1 sigma on
#     a volatile one, so the volatile name gets stopped out by noise.
#   - A cooldown stops the bot selling a name on its target and buying it
#     straight back in the same cycle.
#   - Optional, all OFF by default because the author's A/B on simulated
#     data did not support them (test them on YOUR data, menu option 5):
#     a trailing stop, an entry filter requiring price above the 50-day
#     average, and IC-weighted signal families.
#
#  Of everything tried, ONE change improved both win rate and profit per
#  trade in every test run: sizing stops and targets by ATR. That is the
#  default. The rest is switchable and unproven.
#
#  And the scanner backtest now triggers stops/targets on the session HIGH
#  and LOW rather than the close, because the broker-resting bracket does.
#  This makes results WORSE and more honest.
#
#  Menu option 5 (or: python MyTradingBot.py bench) runs all of the above
#  against the old rules on your own stocks. Nothing here is validated on
#  real market data by its author - run that comparison before believing
#  any of it, and judge expectancy, not win rate.
# =============================================================================

# -----------------------------------------------------------------------------
#           >>>>>>>>>>  PUT YOUR STOCKS HERE  <<<<<<<<<<
#
#  Examples:   MY_STOCKS = ["AAPL", "MSFT", "NVDA"]
#              MY_STOCKS = ["MU", "INTC", "F", "T"]
#  Leave it EMPTY ( MY_STOCKS = [] ) and the bot will automatically pick the
#  10 most-traded names from a liquid candidate pool instead.
# -----------------------------------------------------------------------------
MY_STOCKS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]

# v5.4 BIG UNIVERSE: to analyze hundreds or thousands of stocks, put the
# tickers in a text file (one per line, or comma/space separated) in the
# same folder as this bot and set its name here. If the file exists it
# OVERRIDES the MY_STOCKS list above. The bot scores the whole universe
# once a day and trades only the strongest few names.
MY_STOCKS_FILE = "my_stocks.txt"

# HMM regime model: True = blend Baum-Welch HMM with the classic trend/vol
# rules (recommended). False = classic rules only.
USE_HMM_REGIME = True
HMM_BLEND = 0.5          # 0 = pure rules ... 1 = pure HMM
HMM_REFIT_EVERY = 63     # refit the HMM every N new trading days

# =============================================================================
#  DEPENDENCY BOOTSTRAP - installs missing packages on first run
# =============================================================================
import importlib
import subprocess
import sys


def _ensure_dependencies() -> None:
    required = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "sklearn": "scikit-learn",
        "yfinance": "yfinance",
    }
    missing = []
    for module, pip_name in required.items():
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(pip_name)
    if not missing:
        return
    print("First-time setup: installing %s ..." % ", ".join(missing))
    print("(this needs an internet connection and can take a few minutes)\n")
    for pip_name in missing:
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", pip_name])
        except subprocess.CalledProcessError:
            print("\nCould not install '%s' automatically." % pip_name)
            print("Open a terminal and run:  %s -m pip install %s"
                  % (sys.executable, pip_name))
            input("\nPress Enter to exit...")
            sys.exit(1)
    print("\nSetup complete.\n")


_ensure_dependencies()

# =============================================================================
#  IMPORTS
# =============================================================================
import asyncio                       # noqa: E402
import json                          # noqa: E402
import logging                       # noqa: E402
import time                          # noqa: E402
from dataclasses import dataclass, field   # noqa: E402
from datetime import datetime, timedelta        # noqa: E402
from typing import Dict, List, Optional, Tuple  # noqa: E402

import numpy as np                   # noqa: E402
import pandas as pd                  # noqa: E402
import yfinance as yf                # noqa: E402
from scipy.cluster.hierarchy import leaves_list, linkage   # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.spatial.distance import squareform              # noqa: E402
from scipy.stats import spearmanr    # noqa: E402
from sklearn.covariance import LedoitWolf                  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.FileHandler("hedge_fund_bot.log"), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# CONFIG
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    SYMBOLS: List[str] = field(
        default_factory=lambda: ["SPY", "QQQ", "IWM", "EEM", "AGG", "GLD"]
    )
    BENCHMARK: str = "SPY"               # used for beta + regime detection
    # Universe selection. "etf" = the fixed SYMBOLS list above;
    # "top_volume" = top TOP_N candidates ranked by 3-month average dollar
    # volume (price x volume), computed from market data at startup.
    UNIVERSE: str = "top_volume"
    TOP_N: int = 10
    # EASIEST way to choose your own stocks: the MY_STOCKS list at the very
    # top of this file. Priority: command-line tickers > MY_STOCKS > automatic.
    CUSTOM_SYMBOLS: List[str] = field(default_factory=lambda: list(MY_STOCKS))

    # Strategy selection. "portfolio" = rebalancing allocator;
    # "scanner" = opportunistic trader: enter only high-conviction setups,
    # exit on stop / target / time / signal flip, hold cash otherwise.
    STRATEGY: str = "scanner"
    SCAN_ENTRY_THRESHOLD: float = 0.25   # composite score needed to enter
    SCAN_MAX_POSITIONS: int = 3
    SCAN_STOP_LOSS: float = 0.05         # -5% hard stop per trade (fallback
                                         # when vol-scaled exits are off)
    SCAN_PROFIT_TARGET: float = 0.10     # +10% take-profit (same caveat)
    SCAN_MAX_HOLD_DAYS: int = 15         # time stop (TRADING days, live too)

    # v6.8 volatility-scaled exits. A fixed 5% stop is ~5 sigma on a quiet
    # stock (never hit) and ~1 sigma on a volatile one (hit by pure noise) -
    # the single biggest destroyer of a scanner's win rate. Sizing the stop
    # and target in units of the symbol's own ATR gives every trade the same
    # statistical room to work, so exits reflect the thesis failing rather
    # than the stock breathing.
    SCAN_VOL_SCALED_EXITS: bool = True
    SCAN_ATR_WINDOW: int = 14
    SCAN_STOP_ATR_MULT: float = 2.5      # stop distance = 2.5 x daily ATR%
    SCAN_TARGET_ATR_MULT: float = 5.0    # target = 5 x ATR% (2:1 reward:risk)
    SCAN_MIN_STOP: float = 0.03          # clamps, so the levels stay sane
    SCAN_MAX_STOP: float = 0.12
    SCAN_MIN_TARGET: float = 0.05
    SCAN_MAX_TARGET: float = 0.25

    # v6.8 trailing stop: once a trade has earned SCAN_TRAIL_TRIGGER of its
    # target, the stop follows the high-water mark at SCAN_TRAIL_ATR_MULT
    # ATRs behind it and never drops below the entry plus a small buffer.
    # This converts "was up 8%, closed flat" trades into small winners,
    # which is where win rate is actually won. Checked daily by the bot
    # (the broker-side bracket keeps the ORIGINAL stop as the hard floor).
    # DEFAULT OFF. Across three simulated markets the trailing stop moved
    # win rate around by +4/-1/0 points and cost expectancy on average -
    # i.e. it was noise, not an edge, on that test. It is a real technique
    # and this test is a poor proxy for momentum in live markets, so it is
    # one flag away: flip it True and re-run `bench` on your own history.
    SCAN_TRAIL_ENABLED: bool = False
    SCAN_TRAIL_TRIGGER: float = 0.5      # arm after 50% of the way to target
    SCAN_TRAIL_ATR_MULT: float = 2.0
    SCAN_TRAIL_MIN_LOCK: float = 0.005   # never trail below entry +0.5%

    # v6.8 entry quality filters.
    # Trend confirmation: the composite mixes mean-reversion families, so it
    # can flag a falling knife as a bargain. Requiring price above its
    # SCAN_TREND_SMA-day average keeps entries on the side of the trend.
    # DEFAULT OFF: in the author's A/B (simulated data - see the note in
    # run_bench) the trend filter cut trade count by a third and left
    # expectancy slightly WORSE. It is kept because that test cannot see
    # the momentum persistence real equities have, which is exactly what
    # this filter exploits - so try it with `bench` on your own stocks.
    SCAN_REQUIRE_UPTREND: bool = False
    SCAN_TREND_SMA: int = 50
    # Exit hysteresis: exiting the moment the score dips below zero churns
    # positions on noise, so requiring a decisive flip is reasonable in
    # principle - but it did not pay for itself in the A/B, so the default
    # keeps the original behaviour. Try -0.10 with `bench` on real data.
    SCAN_EXIT_SCORE: float = 0.0
    # Cooldown: without it the bot can sell a name on its target and buy it
    # straight back at the higher price in the same cycle. 1 day is the
    # minimum that fixes that; a longer freeze measured slightly WORSE in
    # the A/B, so the default is the smallest value that does the job.
    SCAN_REENTRY_COOLDOWN_DAYS: int = 1
    # Weight the seven signal families by their trailing information
    # coefficient (as the portfolio strategy already does) instead of a
    # flat average that lets a family which has stopped working vote
    # equally with one that is working.
    # DEFAULT OFF: it produced the WORST expectancy of any variant in the
    # A/B and makes a scanner backtest ~3x slower. Worth re-testing on real
    # data, where the families' information coefficients differ more.
    SCAN_USE_ADAPTIVE_WEIGHTS: bool = False
    # Evaluate stops/targets against the session's HIGH and LOW rather than
    # only the close. The broker-resting bracket triggers intraday, so a
    # close-only backtest quietly reports trades the live bot would never
    # have held. Needs OHLC data (narrow universes); falls back to closes.
    SCAN_INTRADAY_STOPS: bool = True

    # v5.9 Man Group-style volatility-scaled sizing: every position gets an
    # equal RISK budget, not equal dollars. A stock at/below the reference
    # daily vol gets a full slot (1/SCAN_MAX_POSITIONS of capital); more
    # volatile names get proportionally less, floored at MIN_FRAC of a slot.
    SCAN_VOL_SIZING: bool = True
    SCAN_REF_DAILY_VOL: float = 0.015    # 1.5% daily vol = full slot
    SCAN_MIN_WEIGHT_FRAC: float = 0.25   # never below 25% of a slot

    # v5.9 Bridgewater-style correlation cap: skip a candidate whose 60-day
    # return correlation with ANY current holding exceeds this - three
    # semiconductor stocks is one trade at triple size, not three trades.
    SCAN_MAX_CORRELATION: float = 0.70
    SCAN_CORR_WINDOW: int = 60

    # v6.1 broker-resting bracket orders: every scanner BUY carries an
    # attached GTC stop-loss and take-profit that live AT INTERACTIVE
    # BROKERS. They execute the instant price hits them - intraday,
    # overnight, or with the bot completely offline. IB auto-cancels the
    # sibling when one fills. The bot's daily stop/target checks remain as
    # a backstop; time-stop and signal-flip exits still need the bot.
    USE_BRACKET_ORDERS: bool = True

    # v6.2 liquidity floor: symbols averaging less than this in daily
    # dollar volume (price x shares, ~20 days) are excluded from big
    # universes. Below ~$2M/day your own order moves the price and the
    # backtest's slippage assumption is fiction. Applied when loading a
    # wide universe; small hand-picked lists only get a warning.
    LIQUIDITY_FILTER: bool = True
    SCAN_MIN_DOLLAR_VOLUME: float = 2_000_000.0

    # v6.4 connection watchdog: keeps the IB session alive around the
    # clock - pings every WATCHDOG_INTERVAL_SEC, detects dead/zombie links,
    # reconnects automatically with paced retries, and logs every drop so
    # gateway-side problems (competing logins, daily restarts) leave a
    # clear timeline in the log. Note: no code can stop the GATEWAY itself
    # from dropping its link to IBKR - the watchdog minimizes and
    # documents the damage.
    KEEP_CONNECTED: bool = True
    WATCHDOG_INTERVAL_SEC: int = 120

    # Allocation
    ALLOCATOR: str = "hrp"               # "hrp" (recommended) or "mvo"
    MAX_POSITION_SIZE: float = 0.30
    MAX_LEVERAGE: float = 1.0
    TARGET_VOLATILITY: float = 0.12
    RISK_AVERSION: float = 5.0           # MVO only
    SIGNAL_TILT: float = 0.5             # HRP: how strongly scores tilt weights

    # Risk
    MAX_DRAWDOWN: float = 0.15
    STOP_LOSS_PERCENT: float = 0.05
    RISK_FREE_RATE: float = 0.04

    # Regime detection
    REGIME_TREND_WINDOW: int = 200       # benchmark above 200d SMA = risk-on
    REGIME_VOL_WINDOW: int = 20
    REGIME_VOL_PERCENTILE_WINDOW: int = 252
    REGIME_HIGH_VOL_PCT: float = 0.80    # vol above 80th pct = stressed
    EXPOSURE_RISK_ON: float = 1.00
    EXPOSURE_NEUTRAL: float = 0.60
    EXPOSURE_RISK_OFF: float = 0.25

    # Adaptive signal weighting
    ADAPTIVE_LOOKBACK: int = 8           # trailing rebalances used for IC
    IC_FLOOR: float = 0.05               # min weight so no family fully dies

    # CAS-style fundamental value sleeve (live/analyze ONLY - see
    # FundamentalEngine for why it cannot be backtested honestly)
    VALUE_WEIGHT: float = 0.25           # 0 = off; blended into live scores

    # Trading / costs
    REBALANCE_EVERY_N_DAYS: int = 5
    SLIPPAGE_BPS: float = 10.0
    COMMISSION_BPS: float = 1.0
    MIN_TRADE_WEIGHT: float = 0.005

    # Backtest
    BACKTEST_PERIOD: str = "10y"
    TRAINING_WINDOW: int = 300           # >= 252 for 12-1 momentum + buffer
    COV_LOOKBACK: int = 126

    # IB
    ACCOUNT: str = ""        # e.g. "U5759202"; empty = auto-pick the account
                             # with the largest NetLiquidation
    IB_HOST: str = "127.0.0.1"
    IB_PORT: int = 7497
    IB_CLIENT_ID: int = 1
    ORDER_TIMEOUT_SEC: int = 120
    LIMIT_SLIP_PCT: float = 0.005    # marketable limit: pay at most 0.5% through

    # v5.3 fixed daily wake time: the bot runs its cycle at this wall-clock
    # time every trading day, no matter when you started it. 24-hour format.
    RUN_AT: str = "10:00"
    RUN_TIMEZONE: str = "America/New_York"   # US market time (handles DST)


config = Config()

SIGNAL_FAMILIES = [
    "ts_momentum",       # time-series 12-1 momentum
    "xs_momentum",       # cross-sectional momentum rank
    "mean_reversion",    # 20d z-score
    "low_beta",          # betting-against-beta
    "vol_regime",        # per-asset vol expansion/contraction
    "risk_adj_mom",      # rolling Sharpe (quality-of-trend)
    "residual_reversal", # v5.1 Citadel-style stat-arb: fade the 5-day move
                         # NOT explained by the market (beta-adjusted)
]


# --------------------------------------------------------------------------- #
# DATA
# --------------------------------------------------------------------------- #
WIDE_THRESHOLD = 40          # above this many symbols, use the wide engine


class DataManager:

    # v6.8: the narrow fetcher also keeps the session HIGH/LOW panels for
    # the symbols it returns, so the scanner backtest can trigger stops and
    # targets intraday exactly like the broker-resting bracket does. Wide
    # universes keep closes only (2000 symbols x 3 panels is not worth the
    # memory) and transparently fall back to close-only exits.
    last_high: Optional[pd.DataFrame] = None
    last_low: Optional[pd.DataFrame] = None

    @staticmethod
    def _flatten(df: pd.DataFrame) -> pd.DataFrame:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [str(c).lower() for c in df.columns]
        return df

    def fetch_close_matrix(self, symbols: List[str], period: str,
                           min_rows: int = 60) -> pd.DataFrame:
        # v5.4: big universes go through the NaN-tolerant wide fetcher -
        # forcing 2000 stocks onto one perfectly shared history would throw
        # away almost everything (every IPO shortens the panel).
        if len(symbols) > WIDE_THRESHOLD:
            self.last_high = self.last_low = None
            return self.fetch_wide_panel(symbols, period)
        frames = {}
        highs, lows = {}, {}
        for sym in symbols:
            try:
                df = yf.download(sym, period=period, interval="1d",
                                 auto_adjust=True, progress=False)
                if df is None or df.empty:
                    logger.warning("No data for %s", sym)
                    continue
                flat = self._flatten(df)
                s = flat["close"].dropna()
                if s.empty:
                    logger.warning("Only empty/NaN data for %s - skipped", sym)
                    continue
                frames[sym] = s
                if "high" in flat.columns and "low" in flat.columns:
                    highs[sym] = flat["high"]
                    lows[sym] = flat["low"]
                logger.info("Fetched %d bars for %s", len(s), sym)
            except Exception as e:                          # noqa: BLE001
                logger.error("Error fetching %s: %s", sym, e)
        if not frames:
            raise RuntimeError("No price data fetched")

        # Outer-join, then drop offending symbols - never the benchmark -
        # until the shared history reaches min_rows, warning about each.
        panel = pd.concat(frames, axis=1, join="outer").sort_index()
        for sym in list(panel.columns):
            n = int(panel[sym].notna().sum())
            if n < min(min_rows, 60) and sym != config.BENCHMARK:
                logger.warning("Dropping %s: only %d days of price data. "
                               "Recent IPO or bad ticker?", sym, n)
                panel = panel.drop(columns=[sym])
        aligned = panel.dropna()
        while len(aligned) < min_rows and panel.shape[1] > 1:
            firsts = {s: panel[s].first_valid_index()
                      for s in panel.columns if s != config.BENCHMARK}
            if not firsts:
                break
            worst = max(firsts, key=lambda s: firsts[s])
            logger.warning("Dropping %s: its history starts %s, limiting the "
                           "shared history to %d days (%d needed)",
                           worst, firsts[worst].date(), len(aligned), min_rows)
            panel = panel.drop(columns=[worst])
            aligned = panel.dropna()
        if len(aligned) < 2:
            coverage = {s: int(panel[s].notna().sum()) for s in panel.columns}
            raise RuntimeError(
                "No overlapping price history across symbols. "
                "Days of data per symbol: %s" % coverage)
        if len(aligned) < min_rows:
            logger.warning("Shared history is %d days but %d were requested; "
                           "results may be degraded or backtests may refuse "
                           "to run.", len(aligned), min_rows)
        prices = aligned
        # keep the matching intraday panels for the surviving symbols
        keep = [c for c in prices.columns if c in highs and c in lows]
        if len(keep) == len(prices.columns):
            self.last_high = pd.concat({c: highs[c] for c in keep},
                                       axis=1).reindex(prices.index)
            self.last_low = pd.concat({c: lows[c] for c in keep},
                                      axis=1).reindex(prices.index)
        else:
            self.last_high = self.last_low = None
        logger.info("Aligned history: %s to %s (%d days) - limited by the "
                    "youngest symbol", prices.index[0].date(),
                    prices.index[-1].date(), len(prices))
        return prices

    # -- v5.4 wide-universe fetcher ------------------------------------------
    # Downloads in batches of 200 tickers per request (dramatically faster
    # than one-by-one), keeps NaNs instead of forcing a shared history, and
    # caches the panel to disk so the second run on the same day is instant.
    CHUNK = 200
    CACHE_DIR = "price_cache"

    def fetch_wide_panel(self, symbols: List[str], period: str) -> pd.DataFrame:
        import hashlib
        import os
        symbols = list(dict.fromkeys(s.upper() for s in symbols))
        key = hashlib.md5((",".join(sorted(symbols)) + period).encode()
                          ).hexdigest()[:16]
        os.makedirs(self.CACHE_DIR, exist_ok=True)
        today = datetime.now().strftime("%Y%m%d")
        # v6.7: old caches are pruned only AFTER a successful download -
        # they are the fallback when Yahoo is down (HTTP 503 etc.)
        cache_file = os.path.join(
            self.CACHE_DIR, "panel_%s_%s.pkl"
            % (key, datetime.now().strftime("%Y%m%d")))
        if os.path.exists(cache_file):
            logger.info("Loading cached price panel (%s)", cache_file)
            return pd.read_pickle(cache_file)

        logger.info("Batch-downloading %d symbols in chunks of %d "
                    "(first run of the day can take several minutes)...",
                    len(symbols), self.CHUNK)
        frames = []
        dollar_vol: Dict[str, float] = {}
        for i in range(0, len(symbols), self.CHUNK):
            chunk = symbols[i:i + self.CHUNK]
            try:
                df = None
                for attempt in (1, 2):        # v6.7: retry a failed chunk
                    try:
                        df = yf.download(chunk, period=period, interval="1d",
                                         auto_adjust=True, progress=False,
                                         group_by="column", threads=True)
                        if df is not None and not df.empty:
                            break
                    except Exception as chunk_err:          # noqa: BLE001
                        if attempt == 2:
                            raise
                        logger.warning("  chunk %d-%d failed (%s); retrying "
                                       "in 10s...", i + 1, i + len(chunk),
                                       chunk_err)
                        time.sleep(10)
                time.sleep(1.0)               # pace requests politely
                if df is None or df.empty:
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    close = df["Close"]
                    volume = df["Volume"] if "Volume" in df.columns.levels[0] \
                        else None
                else:                        # single symbol in the chunk
                    close = df[["Close"]].rename(columns={"Close": chunk[0]})
                    volume = (df[["Volume"]].rename(
                        columns={"Volume": chunk[0]})
                        if "Volume" in df.columns else None)
                if volume is not None:       # v6.2: 20d avg dollar volume
                    dv = (close.iloc[-20:] * volume.iloc[-20:]).mean()
                    for s, v in dv.items():
                        if np.isfinite(v):
                            dollar_vol[s] = float(v)
                frames.append(close)
                logger.info("  chunk %d-%d: got %d symbols",
                            i + 1, i + len(chunk), close.shape[1])
            except Exception as e:                          # noqa: BLE001
                logger.error("  chunk %d-%d failed: %s", i + 1,
                             i + len(chunk), e)
        got = sum(f.shape[1] for f in frames) if frames else 0
        if not frames or got < len(symbols) * 0.5:
            # v6.7: Yahoo down or rate-limiting (HTTP 503). Fall back to the
            # most recent cached panel - one-day-stale prices beat no cycle
            # for a daily strategy, and resting brackets protect positions
            # regardless.
            import glob
            candidates = sorted(glob.glob(os.path.join(
                self.CACHE_DIR, "panel_%s_*.pkl" % key)))
            if candidates:
                newest = candidates[-1]
                stale_date = newest.rsplit("_", 1)[-1].replace(".pkl", "")
                logger.error(
                    "Yahoo returned data for only %d/%d symbols - FALLING "
                    "BACK TO CACHED PRICES FROM %s. Signals are one session "
                    "stale; entries still use live IB quotes and resting "
                    "brackets protect all positions.",
                    got, len(symbols), stale_date)
                return pd.read_pickle(newest)
            raise RuntimeError(
                "No price data fetched for the universe (Yahoo may be down "
                "or rate-limiting - HTTP 503) and no cached panel exists to "
                "fall back on. Will retry next cycle.")
        panel = pd.concat(frames, axis=1).sort_index()
        panel = panel.loc[:, ~panel.columns.duplicated()]
        # drop symbols with no usable data; keep NaNs elsewhere (the wide
        # signal engine is NaN-tolerant and scores thin names as 0)
        n_before = panel.shape[1]
        good = panel.notna().sum() >= 60
        if config.BENCHMARK in panel.columns:
            good[config.BENCHMARK] = True
        panel = panel.loc[:, good]
        dropped = n_before - panel.shape[1]
        if dropped:
            logger.warning("Dropped %d symbols with <60 days of data "
                           "(IPOs/bad tickers); %d remain",
                           dropped, panel.shape[1])
        # v6.2 liquidity floor: exclude names your own order would move
        if config.LIQUIDITY_FILTER and dollar_vol:
            floor = config.SCAN_MIN_DOLLAR_VOLUME
            illiquid = [s for s in panel.columns
                        if s != config.BENCHMARK
                        and dollar_vol.get(s, 0.0) < floor]
            if illiquid:
                panel = panel.drop(columns=illiquid)
                logger.warning(
                    "Liquidity floor: excluded %d symbols averaging under "
                    "$%.1fM/day dollar volume (thin names where real "
                    "slippage dwarfs the backtest's assumption); %d remain",
                    len(illiquid), floor / 1e6, panel.shape[1])
        try:
            panel.to_pickle(cache_file)
            for old in os.listdir(self.CACHE_DIR):   # prune ONLY on success
                if old.endswith(".pkl") and today not in old:
                    try:
                        os.remove(os.path.join(self.CACHE_DIR, old))
                    except OSError:
                        pass
        except Exception as e:                              # noqa: BLE001
            logger.warning("Could not cache panel: %s", e)
        logger.info("Wide panel: %d symbols, %s to %s (%d days)",
                    panel.shape[1], panel.index[0].date(),
                    panel.index[-1].date(), len(panel))
        return panel


# --------------------------------------------------------------------------- #
# UNIVERSE SELECTION
# Candidate pool of liquid US names; the actual universe is the TOP_N by
# realized average dollar volume over the last 3 months. Deterministic and
# data-driven - no screener API dependency.
# --------------------------------------------------------------------------- #
LIQUID_CANDIDATES = [
    "SPY", "QQQ", "IWM", "NVDA", "TSLA", "AAPL", "MSFT", "AMZN", "META",
    "GOOGL", "AMD", "AVGO", "PLTR", "INTC", "MU", "NFLX", "COIN", "SMCI",
    "BAC", "WFC", "F", "T", "PFE", "XOM", "UBER", "HOOD", "SOFI", "MARA",
    "RIOT", "DKNG", "SNAP", "AAL", "CCL", "NIO", "LCID", "RIVN",
    "EEM", "GLD", "TLT", "XLF",
]


def build_universe(dm: DataManager) -> List[str]:
    if config.UNIVERSE != "top_volume":
        return list(config.SYMBOLS)
    logger.info("Ranking %d candidates by 3-month average dollar volume...",
                len(LIQUID_CANDIDATES))
    dollar_vol: Dict[str, float] = {}
    for sym in LIQUID_CANDIDATES:
        try:
            df = yf.download(sym, period="3mo", interval="1d",
                             auto_adjust=True, progress=False)
            if df is None or df.empty or len(df) < 20:
                continue
            df = DataManager._flatten(df)
            dollar_vol[sym] = float((df["close"] * df["volume"]).mean())
        except Exception as e:                              # noqa: BLE001
            logger.warning("Candidate %s skipped: %s", sym, e)
    if not dollar_vol:
        logger.error("Universe build failed; falling back to ETF list")
        return list(config.SYMBOLS)
    ranked = sorted(dollar_vol, key=dollar_vol.get, reverse=True)
    universe = ranked[: config.TOP_N]
    if config.BENCHMARK not in universe:
        universe.append(config.BENCHMARK)   # regime filter needs its benchmark
    logger.info("Universe (top %d by dollar volume): %s",
                config.TOP_N, universe)
    return universe


# --------------------------------------------------------------------------- #
# SIGNALS - each returns a score per symbol in [-1, 1]
# All functions take a *historical slice* only (point-in-time safe).
# --------------------------------------------------------------------------- #
class SignalEngine:

    @staticmethod
    def compute_scores(prices: pd.DataFrame) -> pd.DataFrame:
        # Rows = symbols, columns = signal families.
        symbols = list(prices.columns)
        rets = prices.pct_change()
        out = pd.DataFrame(0.0, index=symbols, columns=SIGNAL_FAMILIES)

        bench = config.BENCHMARK if config.BENCHMARK in symbols else symbols[0]
        bench_rets = rets[bench]

        # cross-sectional momentum needs all symbols' 126d returns
        if len(prices) > 127:
            r126 = prices.iloc[-1] / prices.iloc[-127] - 1.0
            ranks = r126.rank()                          # 1..n
            n = len(ranks)
            out["xs_momentum"] = ((ranks - 1) / (n - 1)) * 2.0 - 1.0 if n > 1 else 0.0

        for sym in symbols:
            close = prices[sym]
            r = rets[sym].dropna()

            # 1. time-series 12-1 momentum (skip most recent month: reversal)
            if len(close) > 252:
                mom = close.iloc[-22] / close.iloc[-252] - 1.0
                out.loc[sym, "ts_momentum"] = float(np.tanh(mom / 0.20))

            # 2. mean reversion: 20d z-score
            if len(close) > 21:
                w = close.iloc[-20:]
                std = w.std()
                if std > 0:
                    z = (close.iloc[-1] - w.mean()) / std
                    out.loc[sym, "mean_reversion"] = float(np.clip(-z / 2.0, -1, 1))

            # 3. betting-against-beta: prefer low-beta assets
            if len(r) > 126 and sym != bench:
                rw = r.iloc[-126:]
                bw = bench_rets.reindex(rw.index).dropna()
                rw = rw.reindex(bw.index)
                bvar = bw.var()
                if bvar > 0:
                    beta = float(np.cov(rw, bw)[0, 1] / bvar)
                    out.loc[sym, "low_beta"] = float(np.tanh(1.0 - beta))
            elif sym == bench:
                out.loc[sym, "low_beta"] = 0.0

            # 4. per-asset vol regime: expanding vol -> de-risk
            if len(r) > 60:
                v20, v60 = r.iloc[-20:].std(), r.iloc[-60:].std()
                if v60 > 0:
                    out.loc[sym, "vol_regime"] = float(-np.tanh((v20 / v60 - 1) * 2))

            # 5. risk-adjusted momentum (rolling Sharpe)
            if len(r) > 63:
                w = r.iloc[-63:]
                std = w.std()
                if std > 0:
                    sh = (w.mean() / std) * np.sqrt(TRADING_DAYS)
                    out.loc[sym, "risk_adj_mom"] = float(np.tanh(sh / 2.0))

            # 6. residual reversal (Citadel-style stat arb): fade the 5-day
            #    move NOT explained by the market (beta-adjusted residual)
            if len(r) > 130 and sym != bench:
                rw = r.iloc[-126:]
                bw = bench_rets.reindex(rw.index).dropna()
                rw = rw.reindex(bw.index)
                bvar = bw.var()
                if bvar > 0 and len(rw) > 10:
                    beta = float(np.cov(rw, bw)[0, 1] / bvar)
                    resid = rw - beta * bw
                    resid5 = float(resid.iloc[-5:].sum())
                    resid_vol = float(resid.std() * np.sqrt(5))
                    if resid_vol > 0:
                        out.loc[sym, "residual_reversal"] = float(
                            np.clip(-resid5 / (2.0 * resid_vol), -1, 1))

        return out

    # ---- v5.4 vectorized scorer for BIG universes -------------------------- #
    # Same seven signals, computed column-wise across the whole panel at once
    # instead of one symbol at a time: ~100x faster for 2000 symbols, and
    # NaN-tolerant (symbols with too little data simply score 0).
    @staticmethod
    def compute_scores_wide(prices: pd.DataFrame) -> pd.DataFrame:
        # Pure NumPy for speed: a 2000-symbol universe is scored in tens of
        # milliseconds, which is what makes a daily wide backtest feasible.
        # Every signal looks back at most 252 days, so trim the slice first.
        if len(prices) > 260:
            prices = prices.iloc[-260:]
        symbols = list(prices.columns)
        out = pd.DataFrame(0.0, index=symbols, columns=SIGNAL_FAMILIES)
        P = prices.to_numpy(dtype=float)
        n = P.shape[0]
        bench = config.BENCHMARK if config.BENCHMARK in symbols else symbols[0]
        bi = symbols.index(bench)

        import warnings
        with np.errstate(invalid="ignore", divide="ignore"), \
                warnings.catch_warnings():
            # all-NaN columns (recent IPOs) trigger harmless RuntimeWarnings
            warnings.simplefilter("ignore", RuntimeWarning)
            R = P[1:] / P[:-1] - 1.0

            if n > 127:
                r126 = P[-1] / P[-127] - 1.0
                ranks = pd.Series(r126, index=symbols).rank()
                m = ranks.max()
                if m and m > 1:
                    out["xs_momentum"] = ((ranks - 1) / (m - 1)) * 2.0 - 1.0

            if n > 252:
                out["ts_momentum"] = np.tanh((P[-22] / P[-252] - 1.0) / 0.20)

            if n > 21:
                w = P[-20:]
                std = np.nanstd(w, axis=0, ddof=1)
                z = (P[-1] - np.nanmean(w, axis=0)) / np.where(std > 0,
                                                               std, np.nan)
                out["mean_reversion"] = np.clip(-z / 2.0, -1, 1)

            if n > 130:
                Rw = R[-126:]
                bw = Rw[:, bi]
                bvar = np.nanvar(bw, ddof=1)
                if np.isfinite(bvar) and bvar > 0:
                    xd = Rw - np.nanmean(Rw, axis=0)
                    bd = bw - np.nanmean(bw)
                    valid = np.isfinite(xd)
                    prod = np.where(valid, xd * bd[:, None], 0.0)
                    cnt = valid.sum(axis=0)
                    cov = prod.sum(axis=0) / np.maximum(cnt - 1, 1)
                    beta = np.where(cnt >= 30, cov / bvar, np.nan)
                    out["low_beta"] = np.tanh(1.0 - beta)
                    resid = Rw - np.outer(bw, beta)
                    r5 = resid[-5:]
                    resid5 = np.where(np.isfinite(r5).all(axis=0),
                                      np.nansum(r5, axis=0), np.nan)
                    rvol = np.nanstd(resid, axis=0, ddof=1) * np.sqrt(5)
                    out["residual_reversal"] = np.clip(
                        -resid5 / np.where(rvol > 0, 2.0 * rvol, np.nan),
                        -1, 1)
                    out.iloc[bi, out.columns.get_indexer(
                        ["low_beta", "residual_reversal"])] = 0.0

            if n > 60:
                v20 = np.nanstd(R[-20:], axis=0, ddof=1)
                v60 = np.nanstd(R[-60:], axis=0, ddof=1)
                out["vol_regime"] = -np.tanh(
                    (v20 / np.where(v60 > 0, v60, np.nan) - 1.0) * 2.0)

            if n > 63:
                w = R[-63:]
                std = np.nanstd(w, axis=0, ddof=1)
                sh = (np.nanmean(w, axis=0)
                      / np.where(std > 0, std, np.nan)) * np.sqrt(TRADING_DAYS)
                out["risk_adj_mom"] = np.tanh(sh / 2.0)

        return out.fillna(0.0).clip(-1, 1)

    # ---- score cache: scores at a given date are identical across runs ---- #
    _score_cache: Dict = {}

    @classmethod
    def scores_cached(cls, prices: pd.DataFrame) -> pd.DataFrame:
        # v6.8 FIX: the key must identify WHICH symbols were scored. It used
        # to be (last date, rows, columns) only, so two different ticker
        # lists of the same size over the same period collided and the
        # second one silently received the first one's scores.
        key = (prices.index[-1], len(prices), tuple(prices.columns))
        hit = cls._score_cache.get(key)
        if hit is None:
            if len(cls._score_cache) > 256:   # cap memory on wide backtests
                cls._score_cache.clear()
            if prices.shape[1] > WIDE_THRESHOLD:
                hit = cls.compute_scores_wide(prices)
            else:
                hit = cls.compute_scores(prices)
            cls._score_cache[key] = hit
        return hit

    # ---- adaptive weighting via trailing Information Coefficient ---------- #
    # Weight each signal family by its trailing IC: the Spearman rank
    # correlation between each family score at past rebalance dates and
    # the realized forward returns over the following period.
    # Uses ONLY data inside the given prices (point-in-time safe).
    @staticmethod
    def adaptive_family_weights(prices: pd.DataFrame) -> pd.Series:
        step = config.REBALANCE_EVERY_N_DAYS
        k = config.ADAPTIVE_LOOKBACK
        n = len(prices)
        needed = 253 + step * (k + 1)          # 12-1 momentum warm-up + periods
        equal = pd.Series(1.0 / len(SIGNAL_FAMILIES), index=SIGNAL_FAMILIES)
        if n < needed:
            return equal

        ics = {f: [] for f in SIGNAL_FAMILIES}
        for j in range(k, 0, -1):
            t_sig = n - 1 - j * step           # score date
            t_fwd = t_sig + step               # forward-return end date
            hist = prices.iloc[: t_sig + 1]
            scores = SignalEngine.scores_cached(hist)
            fwd = prices.iloc[t_fwd] / prices.iloc[t_sig] - 1.0
            for fam in SIGNAL_FAMILIES:
                s = scores[fam]
                if s.std() > 0 and fwd.std() > 0:
                    ic, _ = spearmanr(s.values, fwd.reindex(s.index).values)
                    if not np.isnan(ic):
                        ics[fam].append(ic)

        mean_ic = {f: (np.mean(v) if v else 0.0) for f, v in ics.items()}
        raw = pd.Series({f: max(ic, 0.0) + config.IC_FLOOR
                         for f, ic in mean_ic.items()})
        return raw / raw.sum()

    @staticmethod
    def composite(scores: pd.DataFrame, fam_weights: pd.Series) -> pd.Series:
        return (scores * fam_weights).sum(axis=1)


# --------------------------------------------------------------------------- #
# FUNDAMENTAL VALUE SLEEVE (CAS Investment Partners-inspired)
# Tilts toward statistically cheap names: earnings yield, FCF yield and
# book-to-price, compared cross-sectionally, blended into one [-1,+1] score.
# LIVE/ANALYZE ONLY - NEVER BACKTESTED: yfinance supplies only TODAY'S
# fundamentals; scoring old prices with today's ratios would leak the future
# into the backtest (look-ahead bias). Backtests use price signals only.
# --------------------------------------------------------------------------- #
class FundamentalEngine:

    _cache: Dict[Tuple, pd.Series] = {}
    last_values: pd.Series = pd.Series(dtype=float)   # for the analyze screen

    @staticmethod
    def _num(info: dict, key: str) -> float:
        v = info.get(key)
        return float(v) if isinstance(v, (int, float)) and np.isfinite(v) \
            else np.nan

    @classmethod
    def value_scores(cls, symbols: List[str]) -> pd.Series:
        # v5.8: date in the key so a bot running for weeks refreshes
        # fundamentals daily instead of reusing the first day's forever
        key = (datetime.now().strftime("%Y%m%d"),) + tuple(sorted(symbols))
        hit = cls._cache.get(key)
        if hit is not None:
            return hit
        rows = {}
        for sym in symbols:
            try:
                info = yf.Ticker(sym).info or {}
            except Exception as e:                          # noqa: BLE001
                logger.warning("No fundamentals for %s (%s)", sym, e)
                info = {}
            pe = cls._num(info, "trailingPE")
            pb = cls._num(info, "priceToBook")
            fcf = cls._num(info, "freeCashflow")
            mcap = cls._num(info, "marketCap")
            rows[sym] = {
                "earnings_yield": 1.0 / pe if pe and pe > 0 else np.nan,
                "fcf_yield": fcf / mcap if fcf and mcap and mcap > 0
                             else np.nan,
                "book_to_price": 1.0 / pb if pb and pb > 0 else np.nan,
            }
        df = pd.DataFrame(rows).T
        std = df.std(ddof=0)
        z = (df - df.mean()) / std.replace(0, np.nan)
        score = np.tanh(z.mean(axis=1)).fillna(0.0)
        logger.info("Value sleeve: fundamentals for %d/%d symbols",
                    int(df.notna().any(axis=1).sum()), len(symbols))
        cls._cache[key] = score
        return score

    @classmethod
    def blend(cls, price_scores: pd.Series) -> pd.Series:
        """Blend price scores with the value sleeve at VALUE_WEIGHT.
        v5.4: for big universes, fundamentals are fetched only for the
        top-30 price-scored candidates (the only names that could be traded
        today) instead of hammering Yahoo with 2000 requests."""
        if config.VALUE_WEIGHT <= 0:
            return price_scores
        w = config.VALUE_WEIGHT
        if len(price_scores) > 60:
            shortlist = list(price_scores.nlargest(30).index)
            logger.info("Value sleeve: big universe - fundamentals for the "
                        "top %d candidates only", len(shortlist))
            val = cls.value_scores(shortlist)
            cls.last_values = val
            out = price_scores.copy()
            out.loc[shortlist] = (price_scores.loc[shortlist]
                                  + w * val.reindex(shortlist).fillna(0.0)
                                  ) / (1.0 + w)
            return out
        val = cls.value_scores(list(price_scores.index))
        cls.last_values = val
        return (price_scores + w * val.reindex(price_scores.index)
                .fillna(0.0)) / (1.0 + w)


# --------------------------------------------------------------------------- #
# GAUSSIAN HMM (Baum-Welch) - v5.0 regime model
# Leonard Baum, co-creator of this algorithm, co-founded Renaissance
# Technologies. States are inferred from benchmark returns; the CALM state is
# the one with the lowest variance.
# --------------------------------------------------------------------------- #
class GaussianHMM:
    """Minimal k-state Gaussian HMM fitted with Baum-Welch (EM)."""

    def __init__(self, n_states: int = 2, n_iter: int = 40):
        self.k = n_states
        self.n_iter = n_iter

    def _emission(self, x: np.ndarray) -> np.ndarray:
        var = np.maximum(self.var, 1e-10)
        return (np.exp(-0.5 * (x[:, None] - self.mu) ** 2 / var)
                / np.sqrt(2 * np.pi * var))

    def fit(self, x: np.ndarray) -> "GaussianHMM":
        T, k = len(x), self.k
        order = np.argsort(np.abs(x))            # init states as low/high |r|
        chunks = np.array_split(order, k)
        self.mu = np.array([x[c].mean() for c in chunks])
        self.var = np.array([x[c].var() + 1e-8 for c in chunks])
        self.pi = np.full(k, 1.0 / k)
        self.A = (np.full((k, k), 0.05 / max(k - 1, 1))
                  + np.eye(k) * (0.95 - 0.05 / max(k - 1, 1)))

        for _ in range(self.n_iter):
            B = self._emission(x)
            alpha = np.zeros((T, k)); c = np.zeros(T)
            alpha[0] = self.pi * B[0]
            c[0] = alpha[0].sum() + 1e-300; alpha[0] /= c[0]
            for t in range(1, T):
                alpha[t] = (alpha[t - 1] @ self.A) * B[t]
                c[t] = alpha[t].sum() + 1e-300
                alpha[t] /= c[t]
            beta = np.zeros((T, k)); beta[-1] = 1.0
            for t in range(T - 2, -1, -1):
                beta[t] = (self.A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
            gamma = alpha * beta
            gamma /= gamma.sum(1, keepdims=True) + 1e-300
            xi_sum = np.zeros((k, k))
            for t in range(T - 1):
                xi = alpha[t][:, None] * self.A * B[t + 1] * beta[t + 1]
                xi_sum += xi / (xi.sum() + 1e-300)
            self.pi = gamma[0]
            self.A = xi_sum / (xi_sum.sum(1, keepdims=True) + 1e-300)
            w = gamma.sum(0) + 1e-300
            self.mu = (gamma * x[:, None]).sum(0) / w
            self.var = (gamma * (x[:, None] - self.mu) ** 2).sum(0) / w
        return self

    def filtered_probs(self, x: np.ndarray) -> np.ndarray:
        """Causal state probabilities P(state_t | x_1..x_t). No look-ahead."""
        T, k = len(x), self.k
        B = self._emission(x)
        alpha = np.zeros((T, k))
        alpha[0] = self.pi * B[0]
        alpha[0] /= alpha[0].sum() + 1e-300
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A) * B[t]
            alpha[t] /= alpha[t].sum() + 1e-300
        return alpha


class _HMMRegime:
    """Caches fitted HMMs and serves causal P(calm) for the benchmark."""
    MIN_OBS = 300
    _models: Dict[Tuple, GaussianHMM] = {}
    last_p_calm: Optional[float] = None

    @classmethod
    def p_calm(cls, prices: pd.DataFrame) -> Optional[float]:
        bench = (config.BENCHMARK if config.BENCHMARK in prices.columns
                 else prices.columns[0])
        r = prices[bench].pct_change().dropna()
        x = r.values.astype(float)
        if len(x) < cls.MIN_OBS:
            return None
        # Refit only every HMM_REFIT_EVERY new observations; between refits
        # the cached parameters are reused and only the causal filter reruns.
        bucket = len(x) // max(HMM_REFIT_EVERY, 1)
        key = (bench, str(r.index[0]), bucket)
        model = cls._models.get(key)
        if model is None:
            model = GaussianHMM(2, 40).fit(x)
            cls._models[key] = model
            if len(cls._models) % 10 == 1:
                logger.info("HMM refit #%d (T=%d): state vols %s (daily)",
                            len(cls._models), len(x),
                            np.round(np.sqrt(model.var), 4).tolist())
        calm = int(np.argmin(model.var))         # lowest-variance state
        return float(model.filtered_probs(x)[-1, calm])


# --------------------------------------------------------------------------- #
# REGIME DETECTION - scales gross exposure
# v5.0: final exposure blends the classic trend/vol rules with the HMM's
# causal P(calm), turning the old 3-level ladder into a continuous dial.
# --------------------------------------------------------------------------- #
class RegimeDetector:

    @staticmethod
    def _rule_exposure(prices: pd.DataFrame) -> float:
        bench = (config.BENCHMARK if config.BENCHMARK in prices.columns
                 else prices.columns[0])
        px = prices[bench]
        if len(px) < config.REGIME_TREND_WINDOW + 5:
            return config.EXPOSURE_NEUTRAL

        trend_on = px.iloc[-1] > px.iloc[-config.REGIME_TREND_WINDOW:].mean()

        r = px.pct_change().dropna()
        vol_now = r.iloc[-config.REGIME_VOL_WINDOW:].std()
        vol_hist = (r.rolling(config.REGIME_VOL_WINDOW).std()
                    .iloc[-config.REGIME_VOL_PERCENTILE_WINDOW:].dropna())
        vol_pct = float((vol_hist < vol_now).mean()) if len(vol_hist) else 0.5
        low_vol = vol_pct < config.REGIME_HIGH_VOL_PCT

        if trend_on and low_vol:
            return config.EXPOSURE_RISK_ON
        if trend_on or low_vol:
            return config.EXPOSURE_NEUTRAL
        return config.EXPOSURE_RISK_OFF

    @staticmethod
    def exposure_multiplier(prices: pd.DataFrame) -> float:
        rule = RegimeDetector._rule_exposure(prices)
        if not USE_HMM_REGIME:
            return rule
        p = _HMMRegime.p_calm(prices)
        _HMMRegime.last_p_calm = p
        if p is None:                            # not enough history yet
            return rule
        lo, hi = config.EXPOSURE_RISK_OFF, config.EXPOSURE_RISK_ON
        hmm_exp = lo + (hi - lo) * p             # continuous dial in [lo, hi]
        return float(np.clip((1.0 - HMM_BLEND) * rule + HMM_BLEND * hmm_exp,
                             lo, hi))


# --------------------------------------------------------------------------- #
# COVARIANCE + ALLOCATORS
# --------------------------------------------------------------------------- #
def shrunk_cov_annual(returns_window: pd.DataFrame) -> np.ndarray:
    # Ledoit-Wolf shrinkage: shrinks noisy sample cov toward structured
    #     target; much better conditioned than raw sample covariance.
    clean = returns_window.dropna()
    if len(clean) < 30:
        return returns_window.cov().values * TRADING_DAYS
    lw = LedoitWolf().fit(clean.values)
    return lw.covariance_ * TRADING_DAYS


class Allocators:

    # ---- Hierarchical Risk Parity (Lopez de Prado 2016) ------------------- #
    @staticmethod
    def _cluster_var(cov: pd.DataFrame, items: List[str]) -> float:
        sub = cov.loc[items, items].values
        ivp = 1.0 / np.maximum(np.diag(sub), 1e-12)
        ivp /= ivp.sum()
        return float(ivp @ sub @ ivp)

    @classmethod
    def hrp(cls, returns_window: pd.DataFrame) -> pd.Series:
        cov = returns_window.cov()
        corr = returns_window.corr().fillna(0.0)
        dist = np.sqrt(np.clip(0.5 * (1.0 - corr.values), 0.0, 1.0))
        np.fill_diagonal(dist, 0.0)
        link = linkage(squareform(dist, checks=False), method="single")
        order = leaves_list(link)
        sorted_syms = corr.index[order].tolist()

        w = pd.Series(1.0, index=sorted_syms)
        clusters = [sorted_syms]
        while clusters:
            nxt = []
            for cl in clusters:
                if len(cl) < 2:
                    continue
                split = len(cl) // 2
                left, right = cl[:split], cl[split:]
                v_l, v_r = cls._cluster_var(cov, left), cls._cluster_var(cov, right)
                alpha = 1.0 - v_l / (v_l + v_r + 1e-12)
                w[left] *= alpha
                w[right] *= 1.0 - alpha
                nxt += [left, right]
            clusters = nxt
        return (w / w.sum()).reindex(returns_window.columns)

    # ---- position cap with redistribution ---------------------------------- #
    # Clipping at the cap used to send the excess to cash; now excess weight
    # is redistributed to uncapped assets.
    @staticmethod
    def _cap_redistribute(w: pd.Series, cap: float,
                          gross: float = 1.0) -> pd.Series:
        w = w.clip(lower=0.0)
        total = float(w.sum())
        if total <= 0 or gross <= 0:
            return w * 0.0
        gross = min(gross, cap * len(w))     # feasibility ceiling
        w = w * (gross / total)
        for _ in range(20):
            over = w > cap
            if not over.any():
                break
            excess = float((w[over] - cap).sum())
            w[over] = cap
            under = ~over
            under_sum = float(w[under].sum())
            if under_sum <= 0:
                break
            w[under] += excess * w[under] / under_sum
        return w.clip(upper=cap)

    @classmethod
    def hrp_with_signal_tilt(cls, returns_window: pd.DataFrame,
                             composite: pd.Series) -> Dict[str, float]:
        base = cls.hrp(returns_window)
        tilt = 1.0 + config.SIGNAL_TILT * composite.reindex(base.index).fillna(0.0)
        tilt = tilt.clip(lower=0.0)          # strongly negative score -> zero
        w = base * tilt
        w = cls._cap_redistribute(w, config.MAX_POSITION_SIZE)
        return w.to_dict()

    # ---- Mean-variance (kept as option) ------------------------------------ #
    @staticmethod
    def mvo(composite: pd.Series, cov_annual: np.ndarray,
            symbols: List[str]) -> Dict[str, float]:
        mu = composite.reindex(symbols).fillna(0.0).values * 0.10

        def neg_utility(w):
            return -(w @ mu - config.RISK_AVERSION * (w @ cov_annual @ w))

        n = len(symbols)
        res = minimize(neg_utility, np.full(n, 1.0 / n), method="SLSQP",
                       bounds=[(0.0, config.MAX_POSITION_SIZE)] * n,
                       constraints=[{"type": "ineq",
                                     "fun": lambda w: 1.0 - np.sum(w)}],
                       options={"maxiter": 500})
        w = (np.clip(res.x, 0, config.MAX_POSITION_SIZE) if res.success
             else np.full(n, min(1.0 / n, config.MAX_POSITION_SIZE)))
        return {symbols[i]: float(w[i]) for i in range(n)}


# --------------------------------------------------------------------------- #
# SHARED PIPELINE: history -> target weights (used by backtest AND live)
# --------------------------------------------------------------------------- #
def compute_target_weights(prices_hist: pd.DataFrame) -> Dict[str, float]:
    symbols = list(prices_hist.columns)
    rets = prices_hist.pct_change()
    cov_window = rets.iloc[-config.COV_LOOKBACK:]
    cov_annual = shrunk_cov_annual(cov_window)

    scores = SignalEngine.scores_cached(prices_hist)
    fam_w = SignalEngine.adaptive_family_weights(prices_hist)
    composite = SignalEngine.composite(scores, fam_w)

    if config.ALLOCATOR == "hrp":
        weights = Allocators.hrp_with_signal_tilt(cov_window, composite)
    else:
        weights = Allocators.mvo(composite, cov_annual, symbols)

    # Exposure logic:
    # 1) volatility targeting scales exposure UP as well as down, bounded by
    #    MAX_LEVERAGE; excess above the per-position cap is redistributed to
    #    the other assets instead of stalling the whole portfolio
    # 2) regime multiplier is applied LAST so risk-off genuinely cuts risk
    w = pd.Series(weights).reindex(symbols).fillna(0.0)
    gross = float(w.sum())
    if gross > 0:
        wv = w.values
        port_vol = float(np.sqrt(max(wv @ cov_annual @ wv, 1e-12)))
        if port_vol > 0:
            scale = min(config.TARGET_VOLATILITY / port_vol,
                        config.MAX_LEVERAGE / gross)
            w = Allocators._cap_redistribute(
                w, config.MAX_POSITION_SIZE, gross * scale)

    w = w * RegimeDetector.exposure_multiplier(prices_hist)

    w[w < config.MIN_TRADE_WEIGHT] = 0.0
    return {s: float(w[s]) for s in symbols}


# --------------------------------------------------------------------------- #
# BACKTESTER (point-in-time, cost-aware)
# --------------------------------------------------------------------------- #
class Backtester:

    def __init__(self, symbols: List[str]):
        self.symbols = symbols
        self.dm = DataManager()

    def run(self, prices: Optional[pd.DataFrame] = None) -> Dict:
        logger.info("Starting backtest (allocator=%s)...", config.ALLOCATOR)
        if len(self.symbols) > 100 and prices is None:
            raise RuntimeError(
                "The PORTFOLIO backtest/validator supports up to 100 "
                "symbols (it rebalances everything). With a big universe, "
                "use the SCANNER strategy instead - it scores all %d and "
                "trades the best few." % len(self.symbols))
        if prices is None:
            prices = self.dm.fetch_close_matrix(
                self.symbols, config.BACKTEST_PERIOD,
                min_rows=config.TRAINING_WINDOW + 60)
        symbols = list(prices.columns)
        rets = prices.pct_change()
        cost_per_side = (config.SLIPPAGE_BPS + config.COMMISSION_BPS) / 1e4

        n_days, start = len(prices), config.TRAINING_WINDOW
        if n_days <= start + 40:
            raise RuntimeError(
                "Not enough shared history: %d days, need > %d (TRAINING_"
                "WINDOW %d + 40). A symbol with a short history is limiting "
                "the panel - check the 'Dropping ...' warnings above, remove "
                "recent IPOs from your list, or lower TRAINING_WINDOW."
                % (n_days, start + 40, start))

        equity, w = 1.0, np.zeros(len(symbols))
        equity_curve, daily_returns, dates_out = [], [], []
        total_turnover, n_reb = 0.0, 0
        regime_log = []

        for t in range(start, n_days - 1):
            # Rebalance cost is folded into that day's return so the daily
            # series (used by validate mode) is NET of costs.
            cost_factor = 1.0
            if (t - start) % config.REBALANCE_EVERY_N_DAYS == 0:
                hist = prices.iloc[: t + 1]                 # point-in-time
                target = compute_target_weights(hist)
                new_w = np.array([target.get(s, 0.0) for s in symbols])
                turnover = float(np.abs(new_w - w).sum())
                if turnover > config.MIN_TRADE_WEIGHT:
                    cost_factor = 1.0 - turnover * cost_per_side
                    total_turnover += turnover
                    n_reb += 1
                    w = new_w
                regime_log.append(RegimeDetector.exposure_multiplier(hist))

            r_next = np.nan_to_num(rets.iloc[t + 1].values, nan=0.0)
            cash = 1.0 - w.sum()
            gross = float(np.sum(w * (1.0 + r_next)) + cash)
            day_ret = cost_factor * gross - 1.0
            equity *= (1.0 + day_ret)
            w = (w * (1.0 + r_next)) / gross if gross > 0 else w
            daily_returns.append(day_ret)
            equity_curve.append(equity)
            dates_out.append(prices.index[t + 1])

        self.daily = pd.Series(daily_returns, index=pd.DatetimeIndex(dates_out))
        return self._metrics(np.array(daily_returns), np.array(equity_curve),
                             total_turnover, n_reb, regime_log)

    @staticmethod
    def _metrics(daily, curve, turnover, n_reb, regime_log) -> Dict:
        total_return = float(curve[-1] - 1.0)
        years = len(daily) / TRADING_DAYS
        annual_return = float(curve[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
        annual_vol = float(daily.std() * np.sqrt(TRADING_DAYS))
        sharpe = ((annual_return - config.RISK_FREE_RATE) / annual_vol
                  if annual_vol > 0 else 0.0)
        peak = np.maximum.accumulate(curve)
        max_dd = float((curve / peak - 1.0).min())
        downside = daily[daily < 0]
        sortino = ((annual_return - config.RISK_FREE_RATE)
                   / (downside.std() * np.sqrt(TRADING_DAYS))
                   if len(downside) > 1 and downside.std() > 0 else 0.0)
        calmar = annual_return / abs(max_dd) if max_dd < 0 else 0.0

        results = {
            "allocator": config.ALLOCATOR,
            "regime_model": ("hmm_blend %.2f" % HMM_BLEND
                             if USE_HMM_REGIME else "rules_only"),
            "total_return": round(total_return, 4),
            "annual_return": round(annual_return, 4),
            "annual_volatility": round(annual_vol, 4),
            "sharpe_ratio": round(float(sharpe), 3),
            "sortino_ratio": round(float(sortino), 3),
            "calmar_ratio": round(float(calmar), 3),
            "max_drawdown": round(max_dd, 4),
            "win_rate": round(float((daily > 0).mean()), 3),
            "avg_annual_turnover": round(turnover / max(years, 1e-9), 2),
            "n_rebalances": n_reb,
            "avg_regime_exposure": round(float(np.mean(regime_log)), 2),
            "trading_days": len(daily),
        }
        logger.info("Backtest results: %s", results)
        return results


# --------------------------------------------------------------------------- #
# WALK-FORWARD VALIDATION
# Answers: is the strategy robust, or fit to one lucky decade/config?
# 1. out_of_sample_by_year   - performance per calendar year (consistency)
# 2. parameter_sensitivity   - Sharpe when each key parameter is nudged;
#                              a robust strategy degrades gently, an overfit
#                              one collapses
# 3. walk_forward_optimized  - classic WFO: each year, pick the config that
#                              performed best on all PRIOR data only, then
#                              measure it on that unseen year; stitched result
#                              is a fully out-of-sample track record
# --------------------------------------------------------------------------- #
def perf_metrics(daily: pd.Series) -> Dict:
    d = np.asarray(daily.values, dtype=float)
    if len(d) == 0:
        return {}
    curve = np.cumprod(1.0 + d)
    years = len(d) / TRADING_DAYS
    ann = float(curve[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
    vol = float(d.std() * np.sqrt(TRADING_DAYS))
    sharpe = (ann - config.RISK_FREE_RATE) / vol if vol > 0 else 0.0
    peak = np.maximum.accumulate(curve)
    mdd = float((curve / peak - 1.0).min())
    downside = d[d < 0]
    sortino = ((ann - config.RISK_FREE_RATE)
               / (downside.std() * np.sqrt(TRADING_DAYS))
               if len(downside) > 1 and downside.std() > 0 else 0.0)
    return {
        "total_return": round(float(curve[-1] - 1.0), 4),
        "annual_return": round(ann, 4),
        "annual_volatility": round(vol, 4),
        "sharpe_ratio": round(float(sharpe), 3),
        "sortino_ratio": round(float(sortino), 3),
        "max_drawdown": round(mdd, 4),
        "win_rate": round(float((d > 0).mean()), 3),
        "trading_days": len(d),
    }


class WalkForwardValidator:

    REB_GRID = (3, 5, 10)
    TILT_GRID = (0.25, 0.5, 0.75)
    SENSITIVITY = {
        "REBALANCE_EVERY_N_DAYS": (3, 5, 10),
        "SIGNAL_TILT": (0.25, 0.5, 0.75),
        "COV_LOOKBACK": (63, 126, 252),
        "TARGET_VOLATILITY": (0.10, 0.12, 0.15),
    }

    def __init__(self, symbols: List[str]):
        self.symbols = symbols
        self.dm = DataManager()

    def _run_once(self, prices: pd.DataFrame, **overrides) -> pd.Series:
        saved = {k: getattr(config, k) for k in overrides}
        try:
            for k, v in overrides.items():
                setattr(config, k, v)
            bt = Backtester(self.symbols)
            bt.run(prices=prices)
            return bt.daily
        finally:
            for k, v in saved.items():
                setattr(config, k, v)

    @staticmethod
    def _sharpe(daily: pd.Series) -> float:
        d = np.asarray(daily.values, dtype=float)
        if len(d) < 40:
            return float("nan")
        vol = float(d.std() * np.sqrt(TRADING_DAYS))
        if vol <= 0:
            return 0.0
        ann = float(np.prod(1.0 + d) ** (TRADING_DAYS / len(d)) - 1.0)
        return (ann - config.RISK_FREE_RATE) / vol

    def run(self) -> Dict:
        logger.info("Fetching data for validation...")
        if len(self.symbols) > 100:
            raise RuntimeError(
                "Walk-forward validation supports up to 100 symbols (it "
                "runs ~15 portfolio backtests). Validate a representative "
                "subset, or rely on the scanner backtest for big universes.")
        prices = self.dm.fetch_close_matrix(
            self.symbols, config.BACKTEST_PERIOD,
            min_rows=config.TRAINING_WINDOW + 60)
        report: Dict = {}

        # ---- 1. baseline + per-year out-of-sample consistency ------------- #
        logger.info("Validation 1/3: per-year breakdown...")
        base = self._run_once(prices)
        report["baseline_full_period"] = perf_metrics(base)
        yearly = {}
        for yr, grp in base.groupby(base.index.year):
            if len(grp) < 60:
                continue
            m = perf_metrics(grp)
            yearly[str(yr)] = {k: m[k] for k in
                               ("annual_return", "sharpe_ratio", "max_drawdown")}
        report["out_of_sample_by_year"] = yearly

        # ---- 2. parameter sensitivity -------------------------------------- #
        logger.info("Validation 2/3: parameter sensitivity...")
        sens = {}
        for param, values in self.SENSITIVITY.items():
            row = {}
            for v in values:
                d = self._run_once(prices, **{param: v})
                row[str(v)] = round(self._sharpe(d), 3)
            sens[param] = row
            logger.info("  %s: %s", param, row)
        report["parameter_sensitivity_sharpe"] = sens

        # ---- 3. classic walk-forward optimization --------------------------- #
        logger.info("Validation 3/3: walk-forward optimization...")
        grid_daily = {}
        for reb in self.REB_GRID:
            for tilt in self.TILT_GRID:
                grid_daily[(reb, tilt)] = self._run_once(
                    prices, REBALANCE_EVERY_N_DAYS=reb, SIGNAL_TILT=tilt)

        years = sorted({ts.year for ts in base.index})
        pieces, choices = [], {}
        for y in years[1:]:
            train_sharpes = {}
            for key, d in grid_daily.items():
                train = d[d.index.year < y]
                if len(train) >= 252:
                    s = self._sharpe(train)
                    if not np.isnan(s):
                        train_sharpes[key] = s
            if not train_sharpes:
                continue
            best = max(train_sharpes, key=train_sharpes.get)
            oos = grid_daily[best][grid_daily[best].index.year == y]
            if len(oos) > 0:
                pieces.append(oos)
                choices[str(y)] = {
                    "rebalance_days": best[0],
                    "signal_tilt": best[1],
                    "train_sharpe": round(train_sharpes[best], 3),
                    "oos_return": round(float(np.prod(1 + oos.values) - 1), 4),
                }
        if pieces:
            wfo = pd.concat(pieces)
            report["walk_forward_optimized"] = perf_metrics(wfo)
            report["walk_forward_choices_by_year"] = choices

        return report


_ADAPTIVE_CACHE: Dict = {}


def _adaptive_weights_cached(hist: pd.DataFrame) -> pd.Series:
    """Trailing-IC family weights, refreshed every REBALANCE_EVERY_N_DAYS.

    Recomputing them daily means eight extra scoring passes per simulated
    day, which makes a scanner backtest roughly nine times slower for
    weights that barely move between sessions. Reusing a slightly older
    estimate is also point-in-time safe: it can only use LESS recent
    information, never future information."""
    every = max(int(config.REBALANCE_EVERY_N_DAYS), 1)
    key = (tuple(hist.columns), len(hist) // every, config.ADAPTIVE_LOOKBACK)
    hit = _ADAPTIVE_CACHE.get(key)
    if hit is None:
        if len(_ADAPTIVE_CACHE) > 512:
            _ADAPTIVE_CACHE.clear()
        hit = SignalEngine.adaptive_family_weights(hist)
        _ADAPTIVE_CACHE[key] = hit
    return hit


def scanner_composite(hist: pd.DataFrame) -> pd.Series:
    """Composite score the scanner trades on.

    v6.8: optionally weights the seven families by their trailing
    information coefficient (the same machinery the portfolio strategy
    uses) instead of a flat mean in which a family that has stopped
    predicting anything still gets a full vote."""
    scores = SignalEngine.scores_cached(hist)
    if not config.SCAN_USE_ADAPTIVE_WEIGHTS:
        return scores.mean(axis=1)
    fam_w = _adaptive_weights_cached(hist)
    # adaptive weights sum to 1, a flat mean divides by 7; rescale so the
    # score keeps the same [-1, 1] range and SCAN_ENTRY_THRESHOLD still
    # means what it meant before.
    return SignalEngine.composite(scores, fam_w)


def _atr_pct(hist: pd.DataFrame, sym: str,
             highs: Optional[pd.DataFrame] = None,
             lows: Optional[pd.DataFrame] = None) -> float:
    """Average true range over SCAN_ATR_WINDOW days, as a fraction of price.

    Uses true ATR when highs/lows are available, otherwise the standard
    deviation of daily closes - both answer 'how much does this name move
    in a normal day?', which is what the exit levels need."""
    w = max(int(config.SCAN_ATR_WINDOW), 2)
    try:
        close = hist[sym].dropna()
    except KeyError:
        return float("nan")
    if len(close) < w + 1:
        return float("nan")
    last = float(close.iloc[-1])
    if not np.isfinite(last) or last <= 0:
        return float("nan")
    if highs is not None and lows is not None \
            and sym in highs.columns and sym in lows.columns:
        h = highs[sym].reindex(close.index).iloc[-w:]
        l = lows[sym].reindex(close.index).iloc[-w:]
        prev = close.shift(1).iloc[-w:]
        tr = pd.concat([(h - l).abs(), (h - prev).abs(), (l - prev).abs()],
                       axis=1).max(axis=1)
        atr = float(tr.mean())
        if np.isfinite(atr) and atr > 0:
            return atr / last
    vol = float(close.pct_change().iloc[-w:].std())
    return vol if np.isfinite(vol) and vol > 0 else float("nan")


def _exit_levels(atr_pct: float) -> Tuple[float, float]:
    """(stop_fraction, target_fraction) for one trade, both positive.

    v6.8: scaled by the symbol's own ATR so a quiet name is not held
    through a 5-sigma loss and a wild one is not stopped out by a routine
    session. Falls back to the fixed config levels when volatility cannot
    be measured or vol-scaling is switched off."""
    fixed = (config.SCAN_STOP_LOSS, config.SCAN_PROFIT_TARGET)
    if not config.SCAN_VOL_SCALED_EXITS:
        return fixed
    if atr_pct is None or not np.isfinite(atr_pct) or atr_pct <= 0:
        return fixed
    stop = float(np.clip(config.SCAN_STOP_ATR_MULT * atr_pct,
                         config.SCAN_MIN_STOP, config.SCAN_MAX_STOP))
    target = float(np.clip(config.SCAN_TARGET_ATR_MULT * atr_pct,
                           config.SCAN_MIN_TARGET, config.SCAN_MAX_TARGET))
    # never let the target sit inside the stop distance
    target = max(target, stop * 1.2)
    return stop, target


def _trail_stop_price(entry_px: float, peak_px: float, atr_pct: float,
                      stop_pct: float, target_pct: float) -> Optional[float]:
    """Trailing stop level once the trade has run far enough, else None."""
    if not config.SCAN_TRAIL_ENABLED or entry_px <= 0 or peak_px <= 0:
        return None
    gain = peak_px / entry_px - 1.0
    if gain < config.SCAN_TRAIL_TRIGGER * target_pct:
        return None                      # not yet earned a trailing stop
    give = (config.SCAN_TRAIL_ATR_MULT * atr_pct
            if atr_pct and np.isfinite(atr_pct) and atr_pct > 0
            else stop_pct)
    level = peak_px * (1.0 - give)
    floor = entry_px * (1.0 + config.SCAN_TRAIL_MIN_LOCK)
    return max(level, floor)


def _scan_position_weight(vol_daily: float) -> float:
    """v5.9 volatility-scaled position weight (fraction of capital).
    Full slot at/below SCAN_REF_DAILY_VOL, scaled down 1/vol above it,
    floored at SCAN_MIN_WEIGHT_FRAC of a slot. Unknown vol -> the floor
    (conservative: never bet big on a name whose risk we can't measure)."""
    slot = 1.0 / config.SCAN_MAX_POSITIONS
    if not config.SCAN_VOL_SIZING:
        return slot
    if vol_daily is None or not np.isfinite(vol_daily) or vol_daily <= 0:
        return slot * config.SCAN_MIN_WEIGHT_FRAC
    scale = min(1.0, config.SCAN_REF_DAILY_VOL / vol_daily)
    return slot * max(scale, config.SCAN_MIN_WEIGHT_FRAC)


def _corr_conflict(rets_window: pd.DataFrame, sym: str,
                   held: List[str]) -> Optional[str]:
    """v5.9 correlation cap: return the held symbol whose recent return
    correlation with `sym` exceeds SCAN_MAX_CORRELATION, else None.
    Insufficient overlapping data (<30 days) counts as no conflict."""
    if sym not in rets_window.columns:
        return None
    s = rets_window[sym]
    for h in held:
        if h == sym or h not in rets_window.columns:
            continue
        pair = pd.concat([s, rets_window[h]], axis=1).dropna()
        if len(pair) < 30:
            continue
        c = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
        if np.isfinite(c) and c > config.SCAN_MAX_CORRELATION:
            return h
    return None


# --------------------------------------------------------------------------- #
# SCANNER BACKTESTER
# Opportunistic strategy: each day, score every symbol; hold at most
# SCAN_MAX_POSITIONS names whose composite score cleared the entry threshold;
# exit on stop-loss / profit target / time stop / signal flip; cash otherwise.
# Point-in-time (signals use only data through day t, returns applied t->t+1)
# and cost-aware. Limitation to be aware of: stops are evaluated on daily
# CLOSES; real intraday stops would trigger earlier, so live results will
# differ somewhat from this model.
# --------------------------------------------------------------------------- #
class ScannerBacktester:

    def __init__(self, symbols: List[str]):
        self.symbols = symbols
        self.dm = DataManager()

    def run(self, prices: Optional[pd.DataFrame] = None,
            highs: Optional[pd.DataFrame] = None,
            lows: Optional[pd.DataFrame] = None) -> Dict:
        logger.info("Starting SCANNER backtest...")
        if prices is None:
            prices = self.dm.fetch_close_matrix(
                self.symbols, config.BACKTEST_PERIOD,
                min_rows=config.TRAINING_WINDOW + 60)
            highs, lows = self.dm.last_high, self.dm.last_low
        intraday = (config.SCAN_INTRADAY_STOPS and highs is not None
                    and lows is not None)
        logger.info("Stop/target evaluation: %s",
                    "intraday high/low (matches the broker bracket)"
                    if intraday else "daily closes only (optimistic: the "
                    "live bracket would have triggered earlier)")
        rets = prices.pct_change()
        cost = (config.SLIPPAGE_BPS + config.COMMISSION_BPS) / 1e4
        n, start = len(prices), config.TRAINING_WINDOW
        if n <= start + 40:
            raise RuntimeError(
                "Not enough shared history: %d days, need > %d. Remove "
                "recent IPOs or lower TRAINING_WINDOW." % (n, start + 40))

        open_pos: Dict[str, Dict] = {}   # sym -> entry_px, entry_t, weight...
        cooldown: Dict[str, int] = {}    # sym -> first day it may be re-bought
        daily, dates, trades = [], [], []
        sma_win = max(int(config.SCAN_TREND_SMA), 2)

        for t in range(start, n - 1):
            hist = prices.iloc[: t + 1]
            scores = scanner_composite(hist)
            px_t = prices.iloc[t]
            hi_t = highs.iloc[t] if intraday else None
            lo_t = lows.iloc[t] if intraday else None
            # v6.8 FIX: costs used to be charged to a local `equity` variable
            # that was never reported, so every headline metric was gross of
            # commission and slippage. They now hit the day's return, which
            # is what perf_metrics actually reads.
            day_cost = 0.0

            # ---- exits at close of day t ---------------------------------- #
            for sym in list(open_pos):
                p = open_pos[sym]
                px = float(px_t.get(sym, np.nan))
                if not np.isfinite(px) or px <= 0:
                    continue                 # halted/missing bar: hold
                low = float(lo_t.get(sym, np.nan)) if intraday else px
                high = float(hi_t.get(sym, np.nan)) if intraday else px
                if not np.isfinite(low) or low <= 0:
                    low = px
                if not np.isfinite(high) or high <= 0:
                    high = px
                # NB: the trailing stop is evaluated against the peak
                # through YESTERDAY. Folding today's high into the peak
                # before testing today's low would let an exit depend on a
                # price that may not have printed yet - a look-ahead of
                # exactly the kind that flatters backtests.
                peak_sofar = float(p.get("peak", p["entry_px"]))
                held = t - p["entry_t"]
                stop_px = p["entry_px"] * (1.0 - p["stop_pct"])
                tgt_px = p["entry_px"] * (1.0 + p["target_pct"])
                trail_px = _trail_stop_price(p["entry_px"], peak_sofar,
                                             p["atr"], p["stop_pct"],
                                             p["target_pct"])
                reason, exit_px = None, px
                # Stop is checked before target: when a session spans both,
                # assuming the loss filled first is the honest assumption.
                if low <= stop_px:
                    reason, exit_px = "stop", stop_px
                elif trail_px is not None and low <= trail_px:
                    reason, exit_px = "trail", trail_px
                elif high >= tgt_px:
                    reason, exit_px = "target", tgt_px
                elif held >= config.SCAN_MAX_HOLD_DAYS:
                    reason, exit_px = "time", px
                elif float(scores.get(sym, 0.0)) < config.SCAN_EXIT_SCORE:
                    reason, exit_px = "signal", px
                if reason:
                    tr = float(exit_px / p["entry_px"] - 1.0)
                    day_cost += p["weight"] * cost
                    trades.append({"symbol": sym, "ret": tr,
                                   "days": held, "reason": reason,
                                   "weight": p["weight"]})
                    del open_pos[sym]
                    cooldown[sym] = t + config.SCAN_REENTRY_COOLDOWN_DAYS
                else:
                    p["peak"] = max(peak_sofar, high)   # carry into tomorrow

            # ---- entries at close of day t (never during risk-off) -------- #
            if (RegimeDetector.exposure_multiplier(hist)
                    > config.EXPOSURE_RISK_OFF):
                free = config.SCAN_MAX_POSITIONS - len(open_pos)
                if free > 0:
                    cands = scores[scores >= config.SCAN_ENTRY_THRESHOLD]
                    cands = cands.drop(
                        index=[s for s in open_pos if s in cands.index],
                        errors="ignore").sort_values(ascending=False)
                    corr_win = rets.iloc[max(0, t - config.SCAN_CORR_WINDOW):t]
                    vol20 = rets.iloc[max(0, t - 20):t].std()
                    sma = hist.iloc[-sma_win:].mean()
                    taken = 0
                    for sym in cands.index[:50]:   # cap the daily search
                        if taken >= free:
                            break
                        if t < cooldown.get(sym, -1):
                            continue         # v6.8: no instant re-entry
                        entry_px = float(px_t.get(sym, np.nan))
                        if not np.isfinite(entry_px) or entry_px <= 0:
                            continue         # no data for it today (wide)
                        if config.SCAN_REQUIRE_UPTREND:
                            avg = float(sma.get(sym, np.nan))
                            if not np.isfinite(avg) or entry_px < avg:
                                continue     # v6.8: don't buy downtrends
                        clash = _corr_conflict(corr_win, sym,
                                               list(open_pos))
                        if clash:
                            continue         # v5.9: same trade as a holding
                        w = _scan_position_weight(float(vol20.get(sym,
                                                                  np.nan)))
                        atr = _atr_pct(hist, sym, highs, lows)
                        stop_pct, target_pct = _exit_levels(atr)
                        day_cost += w * cost
                        open_pos[sym] = {"entry_px": entry_px,
                                         "entry_t": t, "weight": w,
                                         "atr": atr, "stop_pct": stop_pct,
                                         "target_pct": target_pct,
                                         "peak": entry_px}
                        taken += 1

            # ---- apply next-day returns (fixed-fraction sizing) ------------ #
            r_next = rets.iloc[t + 1]
            day_ret = 0.0
            for sym, p in open_pos.items():
                x = r_next.get(sym, 0.0)
                if np.isfinite(x):
                    day_ret += p["weight"] * float(x)
            day_ret -= day_cost              # net of commission + slippage
            daily.append(day_ret)
            dates.append(prices.index[t + 1])

        self.daily = pd.Series(daily, index=pd.DatetimeIndex(dates))
        results = perf_metrics(self.daily)

        # Equal-weight buy-and-hold of the SAME symbols over the SAME days -
        # if the scanner cannot beat this, its trading adds only costs
        bh = rets.iloc[start + 1:].mean(axis=1)   # skips NaNs per day
        bench = perf_metrics(pd.Series(bh.values, index=self.daily.index))
        results["buy_hold_benchmark"] = {
            k: bench[k] for k in ("annual_return", "sharpe_ratio",
                                  "max_drawdown")}

        # per-trade statistics
        if trades:
            r = np.array([tr["ret"] for tr in trades])
            wins, losses = r[r > 0], r[r <= 0]
            gross_w = wins.sum() if len(wins) else 0.0
            gross_l = -losses.sum() if len(losses) else 0.0
            reasons = {}
            for tr in trades:
                reasons[tr["reason"]] = reasons.get(tr["reason"], 0) + 1
            results.update({
                "n_trades": len(trades),
                "trade_win_rate": round(float((r > 0).mean()), 3),
                "avg_win": round(float(wins.mean()) if len(wins) else 0.0, 4),
                "avg_loss": round(float(losses.mean()) if len(losses) else 0.0, 4),
                "profit_factor": round(float(gross_w / gross_l), 2)
                                 if gross_l > 0 else None,
                "avg_hold_days": round(float(np.mean(
                    [tr["days"] for tr in trades])), 1),
                # Expectancy is the number win rate cannot fake: average
                # profit per trade. A strategy can win 80% of the time and
                # still bleed if the 20% are large.
                "expectancy_per_trade": round(float(r.mean()), 4),
                "exit_reasons": reasons,
            })
        else:
            results["n_trades"] = 0
        logger.info("Scanner backtest results: %s", results)
        return results


# --------------------------------------------------------------------------- #
# v6.8 A/B BENCH - does the new exit/entry logic actually help YOUR stocks?
#
# Runs the scanner over the same history twice: once with the old fixed
# 5%/10% rules and once with volatility-scaled exits, the trailing stop,
# the trend filter and the re-entry cooldown. Same data, same costs, same
# point-in-time discipline - only the rules differ.
#
# Read it in this order: expectancy first (average profit per trade - the
# only number that cannot be gamed), then profit factor, then win rate.
# A win rate that climbs while expectancy falls means the strategy is
# taking profits early and letting losses run, which feels better and
# earns less.
# --------------------------------------------------------------------------- #
BENCH_VARIANTS = {
    "legacy_fixed_5_10": dict(
        SCAN_VOL_SCALED_EXITS=False, SCAN_TRAIL_ENABLED=False,
        SCAN_REQUIRE_UPTREND=False, SCAN_USE_ADAPTIVE_WEIGHTS=False,
        SCAN_REENTRY_COOLDOWN_DAYS=0, SCAN_EXIT_SCORE=0.0),
    "v6_8_DEFAULTS": dict(                       # what the bot ships with
        SCAN_VOL_SCALED_EXITS=True, SCAN_TRAIL_ENABLED=False,
        SCAN_REQUIRE_UPTREND=False, SCAN_USE_ADAPTIVE_WEIGHTS=False,
        SCAN_REENTRY_COOLDOWN_DAYS=1, SCAN_EXIT_SCORE=0.0),
    "plus_exit_hysteresis": dict(                # optional extra
        SCAN_VOL_SCALED_EXITS=True, SCAN_TRAIL_ENABLED=False,
        SCAN_REQUIRE_UPTREND=False, SCAN_USE_ADAPTIVE_WEIGHTS=False,
        SCAN_REENTRY_COOLDOWN_DAYS=3, SCAN_EXIT_SCORE=-0.10),
    "plus_trailing_stop": dict(                  # optional extra
        SCAN_VOL_SCALED_EXITS=True, SCAN_TRAIL_ENABLED=True,
        SCAN_REQUIRE_UPTREND=False, SCAN_USE_ADAPTIVE_WEIGHTS=False,
        SCAN_REENTRY_COOLDOWN_DAYS=1, SCAN_EXIT_SCORE=0.0),
    "plus_trend_filter": dict(                   # optional extra
        SCAN_VOL_SCALED_EXITS=True, SCAN_TRAIL_ENABLED=True,
        SCAN_REQUIRE_UPTREND=True, SCAN_USE_ADAPTIVE_WEIGHTS=False,
        SCAN_REENTRY_COOLDOWN_DAYS=3, SCAN_EXIT_SCORE=-0.10),
    "plus_adaptive_weights": dict(               # optional extra
        SCAN_VOL_SCALED_EXITS=True, SCAN_TRAIL_ENABLED=True,
        SCAN_REQUIRE_UPTREND=True, SCAN_USE_ADAPTIVE_WEIGHTS=True,
        SCAN_REENTRY_COOLDOWN_DAYS=3, SCAN_EXIT_SCORE=-0.10),
}


def run_bench(symbols: List[str], prices: Optional[pd.DataFrame] = None,
              highs: Optional[pd.DataFrame] = None,
              lows: Optional[pd.DataFrame] = None) -> Dict:
    dm = DataManager()
    if prices is None:
        prices = dm.fetch_close_matrix(symbols, config.BACKTEST_PERIOD,
                                       min_rows=config.TRAINING_WINDOW + 60)
        highs, lows = dm.last_high, dm.last_low
    rows, report = [], {}
    for name, overrides in BENCH_VARIANTS.items():
        saved = {k: getattr(config, k) for k in overrides}
        try:
            for k, v in overrides.items():
                setattr(config, k, v)
            SignalEngine._score_cache.clear()
            res = ScannerBacktester(symbols).run(prices=prices, highs=highs,
                                                 lows=lows)
        finally:
            for k, v in saved.items():
                setattr(config, k, v)
        report[name] = res
        rows.append((name, res))

    print()
    print("=" * 100)
    print("SCANNER A/B  -  %d symbols, %s to %s, costs %.0f bps/side"
          % (len(prices.columns), prices.index[0].date(),
             prices.index[-1].date(),
             config.SLIPPAGE_BPS + config.COMMISSION_BPS))
    print("=" * 100)
    print("%-22s %7s %7s %8s %9s %8s %8s %8s"
          % ("variant", "trades", "win%", "expect", "profit_f",
             "ann_ret", "sharpe", "maxDD"))
    print("-" * 100)
    for name, r in rows:
        print("%-22s %7s %6.1f%% %+8.3f%% %9s %7.1f%% %8.2f %7.1f%%"
              % (name, r.get("n_trades", 0),
                 100 * (r.get("trade_win_rate") or 0.0),
                 100 * (r.get("expectancy_per_trade") or 0.0),
                 r.get("profit_factor"), 100 * r["annual_return"],
                 r["sharpe_ratio"], 100 * r["max_drawdown"]))
    print("-" * 100)
    bh = rows[0][1].get("buy_hold_benchmark", {})
    print("%-22s %7s %7s %8s %9s %7.1f%% %8.2f %7.1f%%"
          % ("buy & hold (equal wt)", "-", "-", "-", "-",
             100 * bh.get("annual_return", 0.0),
             bh.get("sharpe_ratio", 0.0),
             100 * bh.get("max_drawdown", 0.0)))
    print("=" * 100)
    print("Exit mix per variant (where the trades actually ended):")
    for name, r in rows:
        print("  %-22s %s" % (name, r.get("exit_reasons", {})))
    print()
    print("Judge expectancy and profit factor FIRST. A higher win rate that")
    print("comes with lower expectancy is a worse strategy that feels nicer.")
    print("And one backtest on one basket is weak evidence: re-run this on")
    print("several baskets and periods before trusting any of it.")
    return report


# --------------------------------------------------------------------------- #
# LIVE TRADING - fully async engine (Python 3.14 compatible)
#
# ib_insync is unmaintained (author passed away in 2024); its successor is
# ib_async. Even ib_async's *blocking* API (IB().connect(), waitOnUpdate())
# breaks on Python 3.14 due to a nest_asyncio incompatibility (ib_async
# issue #200: "RuntimeError: Timeout should be used inside a task").
# The native asyncio API below avoids nest_asyncio entirely and works on 3.14.
#
# Install:  pip install ib_async
# --------------------------------------------------------------------------- #
_TZ_CACHE = {"done": False, "tz": None}


def _run_timezone():
    """Return the configured timezone, installing tzdata on Windows if
    needed; fall back to the computer's local time with a warning.
    v5.8: cached - without this, a machine missing tzdata AND internet
    would retry pip at every scheduling event."""
    if _TZ_CACHE["done"]:
        return _TZ_CACHE["tz"]
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(config.RUN_TIMEZONE)
        _TZ_CACHE.update(done=True, tz=tz)
        return tz
    except Exception:                                       # noqa: BLE001
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install",
                                   "tzdata"])
            from zoneinfo import ZoneInfo
            tz = ZoneInfo(config.RUN_TIMEZONE)
            _TZ_CACHE.update(done=True, tz=tz)
            return tz
        except Exception:                                   # noqa: BLE001
            logger.warning("Timezone database unavailable - interpreting "
                           "RUN_AT=%s as this computer's LOCAL time",
                           config.RUN_AT)
            _TZ_CACHE.update(done=True, tz=None)
            return None


def _next_run_delay(every_n_days: int = 1):
    """Seconds until the next scheduled run: RUN_AT o'clock, RUN_TIMEZONE,
    every_n_days ahead, never on a weekend. Returns (seconds, target_dt)."""
    tz = _run_timezone()
    now = datetime.now(tz) if tz else datetime.now()
    try:
        hh, mm = (int(p) for p in config.RUN_AT.strip().split(":"))
    except Exception:                                       # noqa: BLE001
        logger.warning("Bad RUN_AT=%r (want e.g. '10:00'); using 10:00",
                       config.RUN_AT)
        hh, mm = 10, 0
    target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    target += timedelta(days=every_n_days - 1)
    while target.weekday() >= 5:                 # never Sat/Sun
        target += timedelta(days=1)
    return max((target - now).total_seconds(), 60.0), target


def _import_ib():
    # Prefer maintained ib_async; fall back to legacy ib_insync (<=3.13).
    try:
        import ib_async as ibmod
        logger.info("Using ib_async %s", getattr(ibmod, "__version__", "?"))
        return ibmod
    except ImportError:
        pass
    try:
        import ib_insync as ibmod
        logger.warning("Using legacy ib_insync - unmaintained; "
                       "install ib_async instead: pip install ib_async")
        return ibmod
    except ImportError:
        pass
    # Auto-install ib_async on first live/check use
    print("Installing ib_async (needed for Interactive Brokers)...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install",
                               "ib_async"])
        import ib_async as ibmod
        return ibmod
    except Exception as e:                                  # noqa: BLE001
        raise RuntimeError(
            "No IB library found and auto-install failed (%s). "
            "Install manually with: pip install ib_async" % e)


class LiveTradingEngine:
    # Async live engine. All IB interaction runs inside one asyncio task,
    #     so no nested-event-loop patching is needed.

    STATE_FILE = "bot_state.json"

    def __init__(self):
        self.ibmod = _import_ib()
        self.ib = self.ibmod.IB()
        self.dm = DataManager()
        self.entry_prices: Dict[str, float] = {}
        self.peak_equity: Optional[float] = None
        self.account: str = config.ACCOUNT
        self.entry_dates: Dict[str, datetime] = {}
        # v6.8: each trade carries its own vol-scaled stop/target, the
        # high-water mark for the trailing stop, and the ATR they were
        # derived from. Persisted, so a restart does not silently revert a
        # position to the generic config levels.
        self.pos_meta: Dict[str, Dict[str, float]] = {}
        self.cooldown: Dict[str, datetime] = {}
        self._conn_lock = asyncio.Lock()
        self._ping_lock = asyncio.Lock()
        self._last_ok_ping = 0.0
        self._drops_today = 0
        self._load_state()

    # -- state persistence (v5.6) --------------------------------------------
    # Entry prices and dates used to live only in memory, so an overnight
    # timeout / restart lost them - stops and profit targets then measured
    # from a wrong reference. Now every fill is written to STATE_FILE
    # immediately and reloaded on startup, so the bot's memory of its trades
    # survives restarts, crashes, and reboots.
    def _load_state(self):
        import os
        if not os.path.exists(self.STATE_FILE):
            return
        try:
            with open(self.STATE_FILE, "r") as f:
                data = json.load(f)
            self.entry_prices = {k: float(v) for k, v in
                                 data.get("entry_prices", {}).items()
                                 if v and float(v) > 0}
            self.entry_dates = {}
            for k, v in data.get("entry_dates", {}).items():
                try:
                    self.entry_dates[k] = datetime.fromisoformat(v)
                except (TypeError, ValueError):
                    pass
            if self.peak_equity is None and data.get("peak_equity"):
                self.peak_equity = float(data["peak_equity"])
            self.pos_meta = {k: {kk: float(vv) for kk, vv in v.items()}
                             for k, v in data.get("pos_meta", {}).items()
                             if isinstance(v, dict)}
            self.cooldown = {}
            for k, v in data.get("cooldown", {}).items():
                try:
                    self.cooldown[k] = datetime.fromisoformat(v)
                except (TypeError, ValueError):
                    pass
            if self.entry_prices:
                logger.info("Restored %d saved position(s) from %s: %s",
                            len(self.entry_prices), self.STATE_FILE,
                            {k: round(v, 2)
                             for k, v in self.entry_prices.items()})
        except Exception as e:                              # noqa: BLE001
            logger.warning("Could not load %s (%s); starting fresh. Any open "
                           "positions will be adopted at current price.",
                           self.STATE_FILE, e)

    TRADE_HISTORY_FILE = "trade_history.csv"

    def _log_trade(self, action: str, symbol: str, qty: int, price: float,
                   pnl_pct: Optional[float] = None, note: str = ""):
        """v6.6 permanent trade journal: every fill appended to a CSV that
        is never deleted and survives restarts. Open it in Excel."""
        import csv, os
        try:
            new = not os.path.exists(self.TRADE_HISTORY_FILE)
            with open(self.TRADE_HISTORY_FILE, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["timestamp", "action", "symbol", "shares",
                                "price", "pnl_pct", "note"])
                w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            action, symbol, qty,
                            "%.4f" % price if price else "",
                            "%.2f" % (pnl_pct * 100) if pnl_pct is not None
                            else "", note])
        except Exception as e:                              # noqa: BLE001
            logger.warning("Could not write trade history: %s", e)

    def _save_state(self):
        import os
        tmp = self.STATE_FILE + ".tmp"
        try:
            data = {
                "entry_prices": self.entry_prices,
                "entry_dates": {k: v.isoformat()
                                for k, v in self.entry_dates.items()},
                "pos_meta": self.pos_meta,
                "cooldown": {k: v.isoformat()
                             for k, v in self.cooldown.items()},
                "peak_equity": self.peak_equity,
                "saved_at": datetime.now().isoformat(),
            }
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, self.STATE_FILE)     # atomic: never a partial file
        except Exception as e:                              # noqa: BLE001
            logger.warning("Could not save state to %s: %s",
                           self.STATE_FILE, e)

    # -- connection ---------------------------------------------------------
    CANDIDATE_PORTS = (
        (4001, "IB Gateway LIVE"),
        (4002, "IB Gateway PAPER"),
        (7496, "TWS LIVE"),
        (7497, "TWS PAPER"),
    )

    async def connect(self):
        # Try the configured port first, then every standard IB port,
        # so a wrong IB_PORT setting can no longer stop the bot.
        labels = dict(self.CANDIDATE_PORTS)
        ports = [config.IB_PORT] + [p for p, _ in self.CANDIDATE_PORTS
                                    if p != config.IB_PORT]
        errors = []
        for port in ports:
            try:
                await asyncio.wait_for(
                    self.ib.connectAsync(config.IB_HOST, port,
                                         clientId=config.IB_CLIENT_ID),
                    timeout=15)
                label = labels.get(port, "unknown app")
                note = ("" if port == config.IB_PORT else
                        " (configured port %d did not respond)" % config.IB_PORT)
                logger.warning(">>> CONNECTED on port %d = %s%s <<<",
                               port, label, note)
                try:                     # avoid duplicates on reconnect
                    self.ib.errorEvent -= self._on_ib_error
                except Exception:                           # noqa: BLE001
                    pass
                self.ib.errorEvent += self._on_ib_error
                if "LIVE" in label:
                    logger.warning(">>> THIS IS A LIVE ACCOUNT - REAL MONEY <<<")
                return
            except Exception as e:                          # noqa: BLE001
                errors.append("port %d (%s): %s" % (port,
                              labels.get(port, "?"), e))
                try:
                    self.ib.disconnect()
                except Exception:                           # noqa: BLE001
                    pass
        raise RuntimeError(
            "Could not connect on ANY standard IB port.\n  "
            + "\n  ".join(errors)
            + "\nChecklist: 1) Is TWS or Gateway running AND logged in? "
            "2) API enabled? (Configure > Settings > API > "
            "Enable ActiveX and Socket Clients) "
            "3) 127.0.0.1 in Trusted IPs? "
            "4) Is another program using clientId %d?" % config.IB_CLIENT_ID)

    _BENIGN_IB_CODES = {2104, 2106, 2107, 2108, 2158, 1102, 2100, 2150}

    def _on_ib_error(self, *args):
        # Surface every IB error/warning with its code so order rejections
        # print their REASON instead of stalling silently.
        code = args[1] if len(args) > 1 else None
        if code in self._BENIGN_IB_CODES:
            return
        logger.warning("IB EVENT: %s", args)

    def disconnect(self):
        if self.ib.isConnected():
            self.ib.disconnect()
            logger.info("Disconnected from IB")

    # -- account state (reads locally synced state; non-blocking) ------------
    async def account_value(self) -> float:
        # Logins can hold MULTIPLE accounts and the first NetLiquidation row
        # may belong to an empty one. Read every account; use config.ACCOUNT
        # if set, otherwise the largest positive one.
        values: Dict[str, float] = {}
        for attempt in range(10):
            rows = await self.ib.accountSummaryAsync()
            values = {}
            for row in rows:
                if row.tag == "NetLiquidation":
                    try:
                        values[row.account] = float(row.value)
                    except (TypeError, ValueError):
                        pass
            if config.ACCOUNT:
                v = values.get(config.ACCOUNT, 0.0)
                if v > 0:
                    self.account = config.ACCOUNT
                    return v
            elif values:
                acct, v = max(values.items(), key=lambda kv: kv[1])
                if v > 0:
                    if self.account != acct:
                        logger.warning(
                            "Managing account %s (NetLiquidation %.2f). "
                            "All accounts seen: %s. Set config.ACCOUNT to "
                            "override.", acct, v, values)
                        self.account = acct
                    return v
            await asyncio.sleep(2)
        raise RuntimeError(
            "No account with positive NetLiquidation. Accounts seen: %s. "
            "If a specific account should be used, set config.ACCOUNT."
            % values)

    def current_positions(self) -> Dict[str, float]:
        return {p.contract.symbol: p.position
                for p in self.ib.positions(self.account)}

    def position_avg_costs(self) -> Dict[str, float]:
        # v5.7: IB reports the average cost (per share) for every open
        # position. Used to seed the TRUE entry price for positions that were
        # opened before state persistence existed (or by a previous bot
        # version), so their stops/targets measure from what was actually
        # paid instead of today's price.
        out: Dict[str, float] = {}
        for p in self.ib.positions(self.account):
            try:
                if p.position and p.position > 0 and p.avgCost:
                    cost = float(p.avgCost)
                    if cost > 0 and np.isfinite(cost):
                        out[p.contract.symbol] = cost
            except (AttributeError, TypeError, ValueError):
                continue
        return out

    async def live_prices(self, symbols: List[str]) -> Dict[str, float]:
        contracts = [self.ibmod.Stock(s, "SMART", "USD") for s in symbols]
        try:
            await self.ib.qualifyContractsAsync(*contracts)
        except Exception as e:                              # noqa: BLE001
            logger.warning("Contract qualification error: %s", e)
        # v5.2 fix: qualification can silently fail for a symbol (no conId),
        # and requesting a ticker for an unqualified contract raises
        # "can't be hashed because no 'conId' value exists". Skip those
        # symbols this cycle instead of crashing the whole cycle.
        bad = [c.symbol for c in contracts if not getattr(c, "conId", 0)]
        contracts = [c for c in contracts if getattr(c, "conId", 0)]
        if bad:
            logger.warning("IB could not resolve %s - skipped this cycle. "
                           "Check spelling; thinly traded or ambiguous "
                           "tickers sometimes fail to qualify via SMART.",
                           bad)
        if not contracts:
            return {}

        async def snap() -> Dict[str, float]:
            tickers = await self.ib.reqTickersAsync(*contracts)
            got = {}
            for c, tk in zip(contracts, tickers):
                px = tk.marketPrice()
                if (px is None or np.isnan(px) or px <= 0) and tk.close:
                    px = tk.close
                if px and px > 0 and not np.isnan(px):
                    got[c.symbol] = float(px)
            return got

        out = await snap()
        if len(out) < len(symbols):
            # Live accounts without market-data subscriptions get nan
            # from real-time requests; retry with free delayed data
            logger.warning("Missing real-time prices for %s; retrying with "
                           "delayed market data",
                           [s for s in symbols if s not in out])
            self.ib.reqMarketDataType(3)
            delayed = await snap()
            delayed.update(out)      # prefer real-time where we had it
            out = delayed
        return out

    # -- risk -----------------------------------------------------------------
    def drawdown_ok(self, equity: float) -> bool:
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity
        dd = 1.0 - equity / self.peak_equity
        if dd > config.MAX_DRAWDOWN:
            logger.warning("MAX DRAWDOWN EXCEEDED: %.2f%%", dd * 100)
            return False
        return True

    # -- execution ------------------------------------------------------------
    async def _cancel_open_sells(self, symbol: str):
        """Cancel any resting SELL orders (bracket children) for a symbol.
        MUST run before every bot-initiated sell: selling while a GTC stop
        still rests would later trigger that stop against a flat position
        and short the account."""
        try:
            open_trades = self.ib.openTrades()
        except Exception:                                   # noqa: BLE001
            return
        n = 0
        for t in open_trades:
            try:
                if (t.contract.symbol == symbol
                        and t.order.action == "SELL" and not t.isDone()):
                    self.ib.cancelOrder(t.order)
                    n += 1
            except Exception:                               # noqa: BLE001
                continue
        if n:
            logger.info("Cancelled %d resting sell order(s) for %s before "
                        "bot-initiated exit", n, symbol)
            await asyncio.sleep(1)              # let the cancels register

    async def place_bracket_order(self, symbol: str, qty: int, price: float,
                                  stop_pct: Optional[float] = None,
                                  target_pct: Optional[float] = None):
        """v6.1: BUY with attached GTC stop-loss and take-profit resting at
        IB. Prices are set from the reference price at submission; the
        actual fill can differ slightly, so protection levels are within a
        fraction of a percent of the ideal - vastly better than none."""
        if qty <= 0 or not price or price <= 0:
            return
        if not await self._verify_link():
            raise RuntimeError(
                "IB link unresponsive before %s bracket order "
                "(verified twice); will retry next cycle" % symbol)
        contract = self.ibmod.Stock(symbol, "SMART", "USD")
        await self.ib.qualifyContractsAsync(contract)
        if not getattr(contract, "conId", 0):
            logger.error("IB could not resolve symbol %s; order skipped.",
                         symbol)
            return
        # v6.8: the resting bracket uses THIS trade's vol-scaled levels, so
        # the broker-side protection matches what the backtest modelled.
        sp = stop_pct if stop_pct and stop_pct > 0 else config.SCAN_STOP_LOSS
        tg = (target_pct if target_pct and target_pct > 0
              else config.SCAN_PROFIT_TARGET)
        lmt = round(price * (1 + config.LIMIT_SLIP_PCT), 2)
        tp = round(price * (1 + tg), 2)
        sl = round(price * (1 - sp), 2)
        if not hasattr(self.ib, "bracketOrder"):
            logger.warning("This IB library has no bracketOrder support - "
                           "falling back to a plain order for %s (no "
                           "broker-resting stop). Install ib_async for "
                           "bracket protection.", symbol)
            await self.place_order(symbol, qty, price=price)
            return
        bracket = self.ib.bracketOrder("BUY", qty, limitPrice=lmt,
                                       takeProfitPrice=tp,
                                       stopLossPrice=sl)
        for i, o in enumerate(bracket):
            if i > 0:
                o.tif = "GTC"           # children survive overnight/restarts
            if self.account:
                o.account = self.account
        trades = [self.ib.placeOrder(contract, o) for o in bracket]
        parent = trades[0]

        deadline = time.time() + config.ORDER_TIMEOUT_SEC
        while not parent.isDone() and time.time() < deadline:
            await asyncio.sleep(0.5)
        if not parent.isDone():
            logger.error("Bracket parent for %s not done in %ds; cancelling "
                         "all three legs", symbol, config.ORDER_TIMEOUT_SEC)
            for t in trades:
                try:
                    self.ib.cancelOrder(t.order)
                except Exception:                           # noqa: BLE001
                    pass
            return
        fill = parent.orderStatus.avgFillPrice
        if not fill or fill <= 0 or not np.isfinite(fill):
            fill = price
        logger.info("Executed BUY %d %s @ %.2f with resting GTC stop %.2f "
                    "and target %.2f AT THE BROKER (protected even if this "
                    "bot is offline)", qty, symbol, fill, sl, tp)
        self._log_trade("BUY", symbol, qty, fill, None,
                        "bracket: stop %.2f / target %.2f" % (sl, tp))
        self.entry_prices[symbol] = fill
        self.entry_dates[symbol] = datetime.now()
        self._save_state()

    async def place_order(self, symbol: str, qty: int,
                          price: Optional[float] = None, note: str = ""):
        if qty == 0:
            return
        # Verify the Gateway<->IBKR link is actually alive BEFORE submitting
        # (Error 1100 outages leave the local socket up while orders go
        # nowhere). If the ping fails, the cycle retries later.
        if not await self._verify_link():
            raise RuntimeError(
                "IB link unresponsive before %s order (verified twice); "
                "will retry next cycle" % symbol)

        action = "BUY" if qty > 0 else "SELL"
        if action == "SELL":
            await self._cancel_open_sells(symbol)   # never race a GTC stop
        contract = self.ibmod.Stock(symbol, "SMART", "USD")
        await self.ib.qualifyContractsAsync(contract)
        if not getattr(contract, "conId", 0):
            logger.error("IB could not resolve symbol %s; order skipped. "
                         "Check the ticker spelling.", symbol)
            return
        # Marketable LIMIT instead of market order - fills immediately like a
        # market order in normal conditions, but caps the worst price at 0.5%
        # through, so a delayed fill can never hit at a crazy price.
        if price and price > 0:
            slip = config.LIMIT_SLIP_PCT
            lmt = round(price * (1 + slip), 2) if qty > 0 else \
                  round(price * (1 - slip), 2)
            order = self.ibmod.LimitOrder(action, abs(qty), lmt)
        else:
            order = self.ibmod.MarketOrder(action, abs(qty))
        if self.account:
            order.account = self.account   # required with multiple accounts
        trade = self.ib.placeOrder(contract, order)

        deadline = time.time() + config.ORDER_TIMEOUT_SEC
        while not trade.isDone() and time.time() < deadline:
            await asyncio.sleep(0.5)

        if not trade.isDone():
            logger.error("Order for %s not done in %ds; order history:",
                         symbol, config.ORDER_TIMEOUT_SEC)
            for entry in trade.log:
                logger.error("  %s | code=%s | %s", entry.status,
                             entry.errorCode, entry.message)
            self.ib.cancelOrder(trade.order)
            for _ in range(30):                 # confirm the cancel landed
                if trade.isDone():
                    break
                await asyncio.sleep(0.5)
            logger.error("Final order status for %s: %s",
                         symbol, trade.orderStatus.status)
            return
        fill = trade.orderStatus.avgFillPrice
        # IB sometimes reports avgFillPrice=0 briefly (esp. paper accounts).
        # Never store 0 as an entry price - fall back to the reference price.
        if not fill or fill <= 0 or not np.isfinite(fill):
            fill = price if (price and price > 0) else 0.0
        logger.info("Executed %s %d %s @ %.2f", action, abs(qty), symbol, fill)
        if action == "SELL":
            entry = self.entry_prices.get(symbol)
            pnl = (fill / entry - 1.0) if entry and entry > 0 and fill else None
            self._log_trade("SELL", symbol, abs(qty), fill, pnl, note)
        else:
            self._log_trade("BUY", symbol, abs(qty), fill, None, note)
        if action == "BUY":
            if fill > 0:
                self.entry_prices[symbol] = fill
                self.entry_dates[symbol] = datetime.now()
            else:
                logger.warning("%s filled but no price reported; the next "
                               "cycle will adopt the market price as entry",
                               symbol)
                self.entry_prices.pop(symbol, None)
                self.entry_dates[symbol] = datetime.now()
        else:                                # SELL: position closed
            self.entry_prices.pop(symbol, None)
            self.entry_dates.pop(symbol, None)
        self._save_state()                   # persist immediately after fill

    # -- main loop --------------------------------------------------------------
    async def _scanner_cycle(self):
        logger.info("=== SCANNER CYCLE START ===")
        capital = await self.account_value()
        # v5.4 wide-universe flow: score the WHOLE universe from history
        # first, then ask IB for live prices only for open positions plus
        # the top candidates - qualifying 2000 contracts would be slow and
        # rate-limited, and only a handful of names can be traded today.
        hist = await asyncio.to_thread(
            self.dm.fetch_close_matrix, config.SYMBOLS, "2y")
        scores = await asyncio.to_thread(scanner_composite, hist)
        scores = await asyncio.to_thread(FundamentalEngine.blend, scores)
        top = scores.sort_values(ascending=False)
        logger.info("Top scores (of %d symbols): %s", len(scores),
                    {k: round(float(v), 2) for k, v in top.head(10).items()})
        shortlist = list(dict.fromkeys(
            list(self.entry_prices)
            + [s for s in self.current_positions() if s in config.SYMBOLS]
            + list(top.head(max(config.SCAN_MAX_POSITIONS * 3, 10)).index)))
        prices_now = await self.live_prices(shortlist)

        if not self.drawdown_ok(capital):
            for sym in list(self.entry_prices):
                pos = int(self.current_positions().get(sym, 0))
                if pos > 0:
                    await self.place_order(sym, -pos)
            logger.error("Trading halted on drawdown breach")
            return False

        now = datetime.now()
        positions = self.current_positions()

        # Adopt any bot-symbol position without a valid saved entry price.
        # v5.7: seed the entry from IB's AVERAGE COST (what was actually paid)
        # so positions opened before persistence - or by an older bot version
        # - get their TRUE basis, not today's price. Only if IB has no cost do
        # we fall back to the current price. Saved once so it never drifts.
        adopted = False
        avg_costs = self.position_avg_costs()
        for sym, pos in positions.items():
            if pos > 0 and sym in config.SYMBOLS:
                entry = self.entry_prices.get(sym)
                if not entry or entry <= 0 or not np.isfinite(entry):
                    cost = avg_costs.get(sym)
                    if cost and cost > 0:
                        self.entry_prices[sym] = float(cost)
                        self.entry_dates.setdefault(sym, now)
                        adopted = True
                        logger.warning("Seeded %s entry from IB average cost "
                                       "$%.2f (position pre-dates saved "
                                       "state).", sym, cost)
                    else:
                        px = prices_now.get(sym)
                        if px and px > 0:
                            self.entry_prices[sym] = float(px)
                            self.entry_dates.setdefault(sym, now)
                            adopted = True
                            logger.warning("Adopted %s at current price $%.2f "
                                           "(IB reported no average cost).",
                                           sym, px)
                        else:
                            self.entry_prices.pop(sym, None)
        # every live position needs exit levels; seed any that lack them
        for sym, entry in self.entry_prices.items():
            if sym not in self.pos_meta and entry and entry > 0:
                atr = _atr_pct(hist, sym)
                sp, tg = _exit_levels(atr)
                self.pos_meta[sym] = {
                    "stop_pct": sp, "target_pct": tg,
                    "atr": float(atr) if np.isfinite(atr) else 0.0,
                    "peak": float(max(entry, prices_now.get(sym, entry)))}
                adopted = True
        if adopted:
            self._save_state()

        # ---- exits ---------------------------------------------------------- #
        pruned = False
        for sym in list(self.entry_prices):
            pos = int(positions.get(sym, 0))
            if pos <= 0:
                entry = self.entry_prices.get(sym)
                self._log_trade("SELL", sym, 0, 0.0, None,
                                "closed at broker (bracket stop/target "
                                "filled; entry was %.2f - see IB statement "
                                "for exit price)" % (entry or 0.0))
                self.entry_prices.pop(sym, None)
                self.entry_dates.pop(sym, None)
                self.pos_meta.pop(sym, None)
                self.cooldown[sym] = now + timedelta(
                    days=max(config.SCAN_REENTRY_COOLDOWN_DAYS, 0))
                pruned = True
                continue
            px = prices_now.get(sym)
            if not px:
                continue
            entry = self.entry_prices.get(sym, 0.0)
            if not entry or entry <= 0 or not np.isfinite(entry):
                continue                     # adoption above will fix next pass
            tr = px / entry - 1.0
            # v6.8 FIX: the backtest's time stop counts TRADING days; this
            # used to count calendar days, so live positions were cut about
            # a third earlier than anything that was ever validated.
            entered = self.entry_dates.get(sym, now)
            held = int(np.busday_count(entered.date(), now.date()))
            meta = self.pos_meta.setdefault(sym, {})
            stop_pct = float(meta.get("stop_pct") or config.SCAN_STOP_LOSS)
            target_pct = float(meta.get("target_pct")
                               or config.SCAN_PROFIT_TARGET)
            atr = float(meta.get("atr") or 0.0)
            peak = max(float(meta.get("peak") or entry), px)
            if peak != meta.get("peak"):
                meta["peak"] = peak
                pruned = True                # peak moved: persist it below
            trail_px = _trail_stop_price(entry, peak, atr, stop_pct,
                                         target_pct)
            reason = None
            if tr <= -stop_pct:
                reason = "stop-loss"
            elif trail_px is not None and px <= trail_px:
                reason = "trailing-stop"
            elif tr >= target_pct:
                reason = "profit-target"
            elif held >= config.SCAN_MAX_HOLD_DAYS:
                reason = "time-stop"
            elif float(scores.get(sym, 0.0)) < config.SCAN_EXIT_SCORE:
                reason = "signal-flip"
            if reason:
                logger.info("EXIT %s (%s): %.2f%% after %d days",
                            sym, reason, tr * 100, held)
                await self.place_order(sym, -pos, price=px, note=reason)
                self.entry_prices.pop(sym, None)
                self.entry_dates.pop(sym, None)
                self.pos_meta.pop(sym, None)
                self.cooldown[sym] = now + timedelta(
                    days=max(config.SCAN_REENTRY_COOLDOWN_DAYS, 0))
                pruned = True
        if pruned:
            self._save_state()               # keep the state file in sync

        # ---- entries -------------------------------------------------------- #
        if (RegimeDetector.exposure_multiplier(hist)
                > config.EXPOSURE_RISK_OFF):
            free = config.SCAN_MAX_POSITIONS - len(self.entry_prices)
            if free > 0:
                cands = scores[scores >= config.SCAN_ENTRY_THRESHOLD]
                cands = cands.drop(
                    index=[s for s in self.entry_prices
                           if s in cands.index],
                    errors="ignore").sort_values(ascending=False)
                hist_rets = hist.pct_change()
                corr_win = hist_rets.iloc[-config.SCAN_CORR_WINDOW:]
                vol20 = hist_rets.iloc[-20:].std()
                sma = hist.iloc[-max(int(config.SCAN_TREND_SMA), 2):].mean()
                held_syms = list(dict.fromkeys(
                    list(self.entry_prices)
                    + [s for s, p in positions.items()
                       if p > 0 and s in config.SYMBOLS]))
                taken = 0
                for sym in cands.index[:50]:       # cap the daily search
                    if taken >= free:
                        break
                    px = prices_now.get(sym)
                    if not px:
                        continue
                    cool = self.cooldown.get(sym)
                    if cool and now < cool:
                        logger.info("SKIP %s: cooling off after a recent "
                                    "exit (until %s) - re-buying a name the "
                                    "same week it stopped out is how a "
                                    "scanner churns commission", sym,
                                    cool.strftime("%Y-%m-%d"))
                        continue
                    if config.SCAN_REQUIRE_UPTREND:
                        avg = float(sma.get(sym, np.nan))
                        if not np.isfinite(avg) or px < avg:
                            logger.info("SKIP %s: below its %d-day average "
                                        "($%.2f vs $%.2f) - the score likes "
                                        "it but the trend does not",
                                        sym, config.SCAN_TREND_SMA, px, avg)
                            continue
                    clash = _corr_conflict(corr_win, sym, held_syms)
                    if clash:
                        logger.info("SKIP %s: %.0f%%+ correlated with held "
                                    "%s - same trade, not diversification",
                                    sym, config.SCAN_MAX_CORRELATION * 100,
                                    clash)
                        continue
                    w = _scan_position_weight(float(vol20.get(sym, np.nan)))
                    dollars = capital * w
                    qty = int(dollars / px)
                    if qty <= 0:
                        logger.info("SKIP %s: vol-scaled budget $%.0f cannot "
                                    "buy one share at $%.2f", sym, dollars, px)
                        continue
                    atr = _atr_pct(hist, sym)
                    stop_pct, target_pct = _exit_levels(atr)
                    logger.info("ENTER %s: score %.2f, %d shares @ ~$%.2f "
                                "(weight %.1f%% of capital, 20d vol %.1f%%/d, "
                                "stop -%.1f%% / target +%.1f%% sized off a "
                                "%.1f%% ATR)",
                                sym, float(scores[sym]), qty, px, w * 100,
                                float(vol20.get(sym, np.nan)) * 100,
                                stop_pct * 100, target_pct * 100,
                                (atr or 0.0) * 100)
                    if config.USE_BRACKET_ORDERS:
                        await self.place_bracket_order(sym, qty, px,
                                                       stop_pct, target_pct)
                    else:
                        await self.place_order(sym, qty, price=px)
                    if sym in self.entry_prices:      # i.e. the order filled
                        self.pos_meta[sym] = {
                            "stop_pct": stop_pct, "target_pct": target_pct,
                            "atr": float(atr) if np.isfinite(atr) else 0.0,
                            "peak": float(self.entry_prices[sym])}
                        self._save_state()
                    held_syms.append(sym)
                    taken += 1
            else:
                logger.info("All %d position slots full",
                            config.SCAN_MAX_POSITIONS)
        else:
            logger.info("Risk-off regime: no new entries today")

        logger.info("=== SCANNER CYCLE END ===")
        return True

    async def _one_cycle(self):
        logger.info("=== TRADING CYCLE START ===")
        if len(config.SYMBOLS) > 100:
            logger.error(
                "PORTFOLIO live mode supports up to 100 symbols (it "
                "rebalances and prices every one through IB). Your universe "
                "has %d - set STRATEGY = \"scanner\" instead, which scores "
                "them all and trades the best few.", len(config.SYMBOLS))
            return False
        capital = await self.account_value()
        prices_now = await self.live_prices(config.SYMBOLS)

        # hard stop losses first
        for sym, entry in list(self.entry_prices.items()):
            px = prices_now.get(sym)
            if px and entry > 0 and px / entry - 1 < -config.STOP_LOSS_PERCENT:
                pos = int(self.current_positions().get(sym, 0))
                if pos > 0:
                    logger.warning("STOP LOSS: selling %s", sym)
                    await self.place_order(sym, -pos)
                    self.entry_prices.pop(sym, None)

        if not self.drawdown_ok(capital):
            # SAFETY: only liquidate symbols this bot trades, never personal
            # holdings the bot never bought.
            for sym, pos in self.current_positions().items():
                if pos and sym in config.SYMBOLS:
                    await self.place_order(sym, -int(pos))
            logger.error("Trading halted on drawdown breach "
                         "(bot symbols flattened; other holdings untouched)")
            return False                     # stop the bot

        # same pipeline as backtest -> no research/production drift
        hist = await asyncio.to_thread(
            self.dm.fetch_close_matrix, config.SYMBOLS, "3y")
        target = compute_target_weights(hist)
        logger.info("Targets: %s", {k: round(v, 3) for k, v in target.items()})

        current = self.current_positions()
        for sym in config.SYMBOLS:
            px = prices_now.get(sym)
            if not px:
                logger.warning("No price for %s; skipping", sym)
                continue
            tgt_qty = int(capital * target.get(sym, 0.0) / px)
            delta = tgt_qty - int(current.get(sym, 0))
            if abs(delta) * px < capital * config.MIN_TRADE_WEIGHT:
                continue
            try:
                # v6.8 FIX: pass the reference price so this takes the
                # marketable-LIMIT path. It used to send a bare market
                # order, silently bypassing LIMIT_SLIP_PCT protection.
                await self.place_order(sym, delta, price=px)
            except Exception as e:                          # noqa: BLE001
                logger.error("Order error %s: %s", sym, e)

        logger.info("=== TRADING CYCLE END ===")
        return True

    async def _verify_link(self) -> bool:
        """v6.5 single-flight health ping. Serialized: the watchdog and the
        order pre-flight checks previously pinged CONCURRENTLY, and two
        simultaneous reqCurrentTime calls can starve each other in
        ib_async - faking a dead link and aborting perfectly good orders.
        Now: one ping at a time, a recent success (<60s) is trusted without
        re-pinging, and a single transient miss is retried before the link
        is declared dead."""
        if self.ib.isConnected() and time.time() - self._last_ok_ping < 60:
            return True
        async with self._ping_lock:
            if (self.ib.isConnected()
                    and time.time() - self._last_ok_ping < 60):
                return True
            for attempt in (1, 2):
                try:
                    await asyncio.wait_for(self.ib.reqCurrentTimeAsync(),
                                           timeout=10)
                    self._last_ok_ping = time.time()
                    return True
                except Exception:                           # noqa: BLE001
                    if attempt == 1:
                        await asyncio.sleep(2)   # forgive one transient miss
            return False

    async def _ensure_connected(self) -> bool:
        """Connect if needed, serialized so the watchdog and the trading
        cycle never race each other. Returns True if connected."""
        async with self._conn_lock:
            if self.ib.isConnected():
                return True
            try:
                await self.connect()
                self._last_ok_ping = 0.0     # fresh session: re-verify truly
                return True
            except Exception as e:                          # noqa: BLE001
                logger.warning("Reconnect attempt failed: %s", e)
                return False

    async def _connection_watchdog(self):
        """v6.4: background task keeping the session alive at all times.
        Every WATCHDOG_INTERVAL_SEC it verifies the link with a real ping
        (a zombie socket passes isConnected() but fails the ping), forces
        a reconnect when dead, and paces retries while the Gateway is down
        so it never hammers a broken login."""
        fail_streak = 0
        while True:
            try:
                interval = max(30, config.WATCHDOG_INTERVAL_SEC)
                if fail_streak:
                    interval = min(interval * fail_streak, 900)
                await asyncio.sleep(interval)
                if not self.ib.isConnected():
                    self._drops_today += 1
                    logger.warning("WATCHDOG: connection down (drop #%d "
                                   "today) - reconnecting...",
                                   self._drops_today)
                    ok = await self._ensure_connected()
                    fail_streak = 0 if ok else fail_streak + 1
                    continue
                if await self._verify_link():
                    if fail_streak:
                        logger.info("WATCHDOG: connection healthy again")
                    fail_streak = 0
                else:
                    self._drops_today += 1
                    logger.warning("WATCHDOG: zombie link detected (socket "
                                   "up, IBKR unreachable; drop #%d today) - "
                                   "reconnecting...", self._drops_today)
                    try:
                        self.ib.disconnect()
                    except Exception:                       # noqa: BLE001
                        pass
                    ok = await self._ensure_connected()
                    fail_streak = 0 if ok else fail_streak + 1
                    continue
            except asyncio.CancelledError:
                raise
            except Exception:                               # noqa: BLE001
                logger.exception("WATCHDOG: unexpected error; continuing")
                fail_streak += 1

    async def _sleep_until(self, target, label):
        # v5.5: sleep in short chunks instead of one giant asyncio.sleep.
        # A single 20-hour sleep is fragile: if the PC suspends/hibernates
        # (Windows Update, laptop lid) or the timer is starved, it can fail
        # to fire and the bot looks alive but never wakes - the "doesn't
        # restart after the last scan" symptom. Chunked waiting survives
        # suspend/resume because it re-checks the wall clock every minute,
        # and it emits a heartbeat so you can see it is still counting down.
        tz = _run_timezone()
        CHUNK = 60                          # re-check the clock every minute
        next_heartbeat = 0
        while True:
            now = datetime.now(tz) if tz else datetime.now()
            remaining = (target - now).total_seconds()
            if remaining <= 0:
                return
            # heartbeat roughly every 30 min so the window shows life
            if remaining <= next_heartbeat or next_heartbeat == 0:
                logger.info("Waiting for %s cycle at %s (%.1f h left)...",
                            label, target.strftime("%a %H:%M %Z"),
                            remaining / 3600.0)
                next_heartbeat = remaining - 1800
            await asyncio.sleep(min(CHUNK, remaining))

    async def run(self):
        # Resilient loop. v5.5: cycles run at a FIXED wall-clock time
        # (config.RUN_AT in config.RUN_TIMEZONE) every trading day - scanner
        # daily, portfolio every REBALANCE_EVERY_N_DAYS days. The FIRST cycle
        # runs immediately at startup. Waiting is chunked (see _sleep_until)
        # so the bot reliably wakes even after the machine sleeps, and a
        # missed scheduled time is caught up on the next check instead of
        # being skipped. Errors are logged and retried with backoff.
        consecutive_errors = 0
        run_now = datetime.now().weekday() < 5   # immediate run on weekdays
        watchdog = None
        if config.KEEP_CONNECTED:
            watchdog = asyncio.ensure_future(self._connection_watchdog())
            logger.info("Connection watchdog active: link checked every "
                        "%ds around the clock; drops are reconnected and "
                        "logged automatically", config.WATCHDOG_INTERVAL_SEC)
        try:
            while True:
                if not run_now:
                    every = (1 if config.STRATEGY == "scanner"
                             else config.REBALANCE_EVERY_N_DAYS)
                    delay, target = _next_run_delay(every)
                    logger.info("Next %s cycle scheduled: %s (in %.1f hours). "
                                "Leave this window open; it will keep a "
                                "countdown here.", config.STRATEGY,
                                target.strftime("%A %Y-%m-%d %H:%M %Z"),
                                delay / 3600.0)
                    await self._sleep_until(target, config.STRATEGY)
                run_now = False
                self._drops_today = 0            # fresh count per cycle day
                try:
                    if not await self._ensure_connected():
                        raise RuntimeError("Could not connect to IB")
                    if config.STRATEGY == "scanner":
                        keep_going = await self._scanner_cycle()
                    else:
                        keep_going = await self._one_cycle()
                    if not keep_going:
                        break
                    consecutive_errors = 0
                    logger.info("Cycle complete. Looping back to schedule the "
                                "next run.")
                except (KeyboardInterrupt, asyncio.CancelledError):
                    raise
                except Exception:                           # noqa: BLE001
                    consecutive_errors += 1
                    logger.exception("Cycle failed (attempt %d) - full "
                                     "traceback above; retrying with backoff",
                                     consecutive_errors)
                    if consecutive_errors >= 10:
                        logger.error(
                            "10 consecutive failures - giving up on TODAY'S "
                            "cycle only. The watchdog keeps trying to "
                            "reconnect, and the next scheduled run will "
                            "start fresh tomorrow. Root cause is likely on "
                            "the Gateway side (competing login / daily "
                            "restart / 2FA prompt) - check its window.")
                        consecutive_errors = 0
                        continue         # wait for next scheduled day
                    # v6.3: drop the connection before retrying. During IB
                    # "1100" outages the local socket still reports
                    # connected while the Gateway<->IBKR link is dead, so
                    # without this the retry reuses the zombie socket and
                    # hits the same wall. A forced disconnect makes the
                    # retry path reconnect for real.
                    try:
                        self.ib.disconnect()
                    except Exception:                       # noqa: BLE001
                        pass
                    await asyncio.sleep(min(300 * consecutive_errors, 3600))
                    run_now = True               # retry now, not tomorrow
        except (KeyboardInterrupt, asyncio.CancelledError):
            logger.info("Stopped by user")
        finally:
            if watchdog is not None:
                watchdog.cancel()
            self.disconnect()


# --------------------------------------------------------------------------- #
# CONNECTION DOCTOR - diagnoses IB connectivity.
# Probes every standard IB port and reports, in plain language, what is
# reachable, which account it belongs to, and its NetLiquidation value.
# --------------------------------------------------------------------------- #
async def connection_check():
    ibmod = _import_ib()
    found_any = False
    print("Probing standard Interactive Brokers API ports on 127.0.0.1 ...")
    for port, label in LiveTradingEngine.CANDIDATE_PORTS:
        ib = ibmod.IB()
        try:
            await asyncio.wait_for(
                ib.connectAsync("127.0.0.1", port, clientId=99),
                timeout=8)
            rows = await ib.accountSummaryAsync()
            per_acct = {r.account: r.value for r in rows
                        if r.tag == "NetLiquidation"}
            print("  [CONNECTED] port %d = %s | NetLiquidation by account: %s"
                  % (port, label, per_acct or "unknown"))
            found_any = True
        except Exception as e:                              # noqa: BLE001
            print("  [no answer] port %d = %s (%s)"
                  % (port, label, type(e).__name__))
        finally:
            try:
                ib.disconnect()
            except Exception:                               # noqa: BLE001
                pass
    print()
    if found_any:
        print("Result: at least one IB app is reachable. Live mode will now")
        print("find it automatically even if IB_PORT is set wrong.")
    else:
        print("Result: NOTHING is reachable. This is outside the bot. Check:")
        print("  1) TWS or IB Gateway is running and fully LOGGED IN")
        print("     (not sitting at the login screen)")
        print("  2) API is enabled: Configure > Settings > API >")
        print("     'Enable ActiveX and Socket Clients' is ticked")
        print("  3) 127.0.0.1 is in Trusted IPs in the same screen")
        print("  4) The bot runs on the SAME computer as TWS/Gateway")


# --------------------------------------------------------------------------- #
# ANALYZE MODE - per-symbol breakdown of every analysis tool so the user can
# judge each stock personally.
# --------------------------------------------------------------------------- #
FAMILY_MEANING = {
    "ts_momentum":    "12-month trend (skips last month)",
    "xs_momentum":    "strength vs the other symbols analyzed",
    "mean_reversion": "stretch vs 20-day average (+ = oversold, - = overbought)",
    "low_beta":       "market sensitivity (+ = defensive, - = amplifies SPY)",
    "vol_regime":     "volatility trend (- = vol expanding, caution)",
    "risk_adj_mom":   "quality of recent trend (risk-adjusted)",
    "residual_reversal": "Citadel-style: fade the move NOT explained by SPY",
}


def analyze_symbols(symbols: List[str]):
    dm = DataManager()
    prices = dm.fetch_close_matrix(symbols, "2y")
    rets = prices.pct_change()
    scores = SignalEngine.scores_cached(prices)
    composite = FundamentalEngine.blend(scanner_composite(prices))
    value = FundamentalEngine.last_values
    mult = RegimeDetector.exposure_multiplier(prices)
    regime = ("RISK-ON" if mult >= 0.85 else
              "NEUTRAL" if mult > config.EXPOSURE_RISK_OFF + 0.1
              else "RISK-OFF")

    print()
    print("MARKET REGIME: %s (exposure multiplier %.2f)" % (regime, mult))
    if USE_HMM_REGIME and _HMMRegime.last_p_calm is not None:
        print("HMM probability the market is in its CALM state: %.0f%%"
              % (_HMMRegime.last_p_calm * 100))
    print("Scanner entry threshold: %.2f | max positions: %d"
          % (config.SCAN_ENTRY_THRESHOLD, config.SCAN_MAX_POSITIONS))
    print("=" * 66)

    show = composite.sort_values(ascending=False).index
    if len(show) > 25:
        print("Universe has %d symbols - showing the TOP 20 by composite "
              "score. The scanner sees and ranks all of them daily."
              % len(show))
        show = show[:20]
    for sym in show:
        px = prices[sym]
        r = rets[sym].dropna()
        last = float(px.iloc[-1])
        r3m = float(px.iloc[-1] / px.iloc[-64] - 1) if len(px) > 64 else 0.0
        r1y = float(px.iloc[-1] / px.iloc[-253] - 1) if len(px) > 253 else 0.0
        vol = float(r.iloc[-63:].std() * np.sqrt(TRADING_DAYS))
        hi52 = float(px.iloc[-252:].max())
        off_hi = last / hi52 - 1.0

        print()
        print("%s   $%.2f   composite score: %+.2f" % (sym, last,
                                                       composite[sym]))
        print("  3-month: %+.1f%%   1-year: %+.1f%%   volatility: %.0f%%/yr"
              "   vs 52w high: %+.1f%%"
              % (r3m * 100, r1y * 100, vol * 100, off_hi * 100))
        for fam in SIGNAL_FAMILIES:
            print("  %+ .2f  %-14s %s" % (scores.loc[sym, fam], fam,
                                          FAMILY_MEANING[fam]))
        if sym in value.index:
            print("  %+ .2f  %-14s %s" % (float(value[sym]), "value",
                  "CAS-style cheapness (live/analyze only, weight %.2f)"
                  % config.VALUE_WEIGHT))
        atr = _atr_pct(prices, sym, dm.last_high, dm.last_low)
        sp, tg = _exit_levels(atr)
        sma_n = max(int(config.SCAN_TREND_SMA), 2)
        above = last >= float(px.iloc[-sma_n:].mean())
        print("  exit plan if bought today: stop -%.1f%% / target +%.1f%% "
              "(%.1f%% ATR) | %s its %d-day average"
              % (sp * 100, tg * 100, (atr or 0.0) * 100,
                 "above" if above else "BELOW", sma_n))
        entering = (composite[sym] >= config.SCAN_ENTRY_THRESHOLD
                    and mult > config.EXPOSURE_RISK_OFF
                    and (above or not config.SCAN_REQUIRE_UPTREND))
        if entering:
            verdict = "SCANNER VERDICT: would ENTER this trade"
        elif (composite[sym] >= config.SCAN_ENTRY_THRESHOLD
              and mult <= config.EXPOSURE_RISK_OFF):
            verdict = "SCANNER VERDICT: score qualifies but regime is " \
                      "risk-off - no entry"
        elif composite[sym] >= config.SCAN_ENTRY_THRESHOLD:
            verdict = ("SCANNER VERDICT: score qualifies but the price is "
                       "below its %d-day average - no entry"
                       % config.SCAN_TREND_SMA)
        else:
            verdict = "SCANNER VERDICT: below threshold - no entry"
        print("  " + verdict)
    print()
    print("=" * 66)
    print("Note: these are statistical tendencies, not predictions. No tool")
    print("here or anywhere reliably forecasts short-term prices.")


# =============================================================================
#  INTERACTIVE MENU - what you see when you double-click the file
# =============================================================================
def _load_stock_file() -> List[str]:
    """Load tickers from MY_STOCKS_FILE (one per line, or comma/space
    separated; lines starting with # are comments). Empty list if absent."""
    import os
    if not MY_STOCKS_FILE or not os.path.exists(MY_STOCKS_FILE):
        return []
    try:
        raw = open(MY_STOCKS_FILE, "r", encoding="utf-8-sig").read()
    except Exception as e:                                  # noqa: BLE001
        logger.error("Could not read %s: %s", MY_STOCKS_FILE, e)
        return []
    toks = []
    for line in raw.splitlines():
        line = line.split("#", 1)[0]         # strip comments
        toks.extend(line.replace(",", " ").replace(";", " ").split())
    out, seen = [], set()
    for t in toks:
        t = t.strip().upper().strip("\"'")
        if not t or t.startswith("#") or not t.replace(".", "").replace(
                "-", "").isalnum() or len(t) > 8:
            continue
        if t not in seen:
            seen.add(t)
            out.append(t)
    if out:
        logger.info("Loaded %d tickers from %s", len(out), MY_STOCKS_FILE)
    return out


def _resolve_symbols(tickers: Optional[List[str]] = None) -> List[str]:
    """Priority: explicit tickers > MY_STOCKS_FILE > MY_STOCKS > automatic."""
    chosen = [t.upper() for t in (tickers or []) if t.strip()]
    from_file = False
    if not chosen:
        chosen = _load_stock_file()
        from_file = bool(chosen)
    if not chosen:
        chosen = [s.upper() for s in config.CUSTOM_SYMBOLS]
    source = ("your input" if tickers else
              "%s (%d tickers)" % (MY_STOCKS_FILE, len(chosen)) if from_file
              else "MY_STOCKS list" if chosen
              else "automatic top-volume ranking")
    if chosen:
        chosen = list(dict.fromkeys(chosen))
        if config.BENCHMARK not in chosen:
            chosen.append(config.BENCHMARK)
            logger.info("Added %s as regime/beta benchmark", config.BENCHMARK)
        config.SYMBOLS = chosen
    else:
        config.SYMBOLS = build_universe(DataManager())
    logger.info("SYMBOL SOURCE: %s -> %s", source, config.SYMBOLS)
    return config.SYMBOLS


def _pause():
    print()
    input("Press Enter to return to the menu...")


MENU = """
==================================================================
  MY TRADING BOT v6.8        stocks: {stocks}
  regime model: {regime}
==================================================================
  1) Analyze my stocks           (signal-by-signal breakdown)
  2) Backtest: SCANNER strategy  (enter setups, stops & targets)
  3) Backtest: PORTFOLIO strategy(HRP rebalancing allocator)
  4) Walk-forward validation     (robustness check - slow!)
  5) Compare exit rules A/B      (do the v6.8 changes help YOUR stocks?)
  6) Check Interactive Brokers connection
  7) START TRADING via Interactive Brokers
  8) Change stock list for this session
  q) Quit
==================================================================
"""


def run_menu():
    session_tickers: Optional[List[str]] = None
    while True:
        stocks = (", ".join(session_tickers) if session_tickers
                  else ", ".join(MY_STOCKS) if MY_STOCKS
                  else "automatic (top volume)")
        regime = ("HMM blend %.0f%% + rules %.0f%%"
                  % (HMM_BLEND * 100, (1 - HMM_BLEND) * 100)
                  if USE_HMM_REGIME else "classic rules only")
        print(MENU.format(stocks=stocks, regime=regime))
        choice = input("Pick an option: ").strip().lower()
        print()

        try:
            if choice == "1":
                syms = _resolve_symbols(session_tickers)
                analyze_symbols(syms)
                _pause()

            elif choice == "2":
                syms = _resolve_symbols(session_tickers)
                print("Running scanner backtest on %s (this can take a few "
                      "minutes)...\n" % ", ".join(syms))
                print(json.dumps(ScannerBacktester(syms).run(), indent=2))
                _pause()

            elif choice == "3":
                syms = _resolve_symbols(session_tickers)
                print("Running portfolio backtest on %s (this can take a few "
                      "minutes)...\n" % ", ".join(syms))
                print(json.dumps(Backtester(syms).run(), indent=2))
                _pause()

            elif choice == "4":
                syms = _resolve_symbols(session_tickers)
                print("Walk-forward validation runs ~15 backtests - expect "
                      "10-30+ minutes.\n")
                if input("Continue? (y/n): ").strip().lower() == "y":
                    print(json.dumps(WalkForwardValidator(syms).run(),
                                     indent=2))
                _pause()

            elif choice == "5":
                syms = _resolve_symbols(session_tickers)
                print("Running 5 scanner backtests to compare exit rules "
                      "on %s - this takes a while...\n" % ", ".join(syms))
                run_bench(syms)
                _pause()

            elif choice == "6":
                asyncio.run(connection_check())
                _pause()

            elif choice == "7":
                syms = _resolve_symbols(session_tickers)
                print("LIVE MODE will place REAL ORDERS in whatever account")
                print("TWS/Gateway is logged into (paper OR real money).")
                print("Port 7497/4002 = paper, 7496/4001 = LIVE.")
                print("Strategy: %s | Stocks: %s"
                      % (config.STRATEGY, ", ".join(syms)))
                print("Schedule: first cycle immediately, then daily at "
                      "%s %s (weekdays only)"
                      % (config.RUN_AT, config.RUN_TIMEZONE))
                print()
                confirm = input("Type YES (all caps) to start, anything "
                                "else to cancel: ").strip()
                if confirm == "YES":
                    logger.warning("LIVE MODE: paper trade extensively "
                                   "before using real money.")
                    asyncio.run(LiveTradingEngine().run())
                else:
                    print("Cancelled.")
                _pause()

            elif choice == "8":
                raw = input("Enter tickers separated by spaces (blank = "
                            "back to MY_STOCKS): ").strip()
                session_tickers = raw.split() if raw else None
                print("Stock list for this session: %s"
                      % (", ".join(t.upper() for t in session_tickers)
                         if session_tickers else "back to MY_STOCKS/auto"))

            elif choice in ("q", "quit", "exit"):
                print("Goodbye. Remember: paper-trade before real money.")
                return

            else:
                print("Unknown option: %r" % choice)

        except KeyboardInterrupt:
            print("\nInterrupted - back to menu.")
        except Exception as e:                              # noqa: BLE001
            logger.exception("That option failed: %s", e)
            print("\nSomething went wrong (full details above and in "
                  "hedge_fund_bot.log). Common causes: no internet, a bad "
                  "ticker symbol, or too little price history.")
            _pause()


# =============================================================================
#  ENTRY POINT
#  - Double-click (no arguments)  -> interactive menu
#  - Command line power users     -> same modes as before, e.g.:
#       python MyTradingBot.py backtest NVDA TSLA
#       python MyTradingBot.py scan | bench | analyze | validate | check
#       python MyTradingBot.py live
# =============================================================================
def main():
    args = sys.argv[1:]
    if not args:
        run_menu()
        return
    mode = args[0]
    tickers = list(dict.fromkeys(a.upper() for a in args[1:] if a.strip()))
    if mode in ("backtest", "compare", "validate", "live", "scan",
                "analyze", "bench"):
        _resolve_symbols(tickers or None)
    if mode == "backtest":
        print(json.dumps(Backtester(config.SYMBOLS).run(), indent=2))
    elif mode == "compare":
        out = {}
        saved_alloc = config.ALLOCATOR          # v6.8: restore afterwards
        try:
            for alloc in ("hrp", "mvo"):
                config.ALLOCATOR = alloc
                out[alloc] = Backtester(config.SYMBOLS).run()
        finally:
            config.ALLOCATOR = saved_alloc
        print(json.dumps(out, indent=2))
    elif mode == "analyze":
        analyze_symbols(config.SYMBOLS)
    elif mode == "scan":
        print(json.dumps(ScannerBacktester(config.SYMBOLS).run(), indent=2))
    elif mode == "bench":
        run_bench(config.SYMBOLS)
    elif mode == "check":
        asyncio.run(connection_check())
    elif mode == "validate":
        print(json.dumps(WalkForwardValidator(config.SYMBOLS).run(), indent=2))
    elif mode == "live":
        logger.warning("LIVE MODE: confirm IB_PORT (7497=paper, 7496=live); "
                       "paper trade extensively first.")
        asyncio.run(LiveTradingEngine().run())
    else:
        logger.error("Unknown mode: %s (backtest | scan | bench | analyze "
                     "| compare | validate | check | live)", mode)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception:                                       # noqa: BLE001
        import traceback
        traceback.print_exc()
        print("\nThe bot hit an unexpected error (details above).")
        input("Press Enter to close this window...")

# -----------------------------------------------------------------------------
#  MAC USERS: double-clicking a .py file usually opens an editor instead of
#  running it. Two options:
#    a) Right-click this file > Open With > Python Launcher, or
#    b) Create a file named "Start Bot.command" in the same folder containing:
#           #!/bin/bash
#           cd "$(dirname "$0")" && python3 MyTradingBot.py
#       then run once in Terminal:  chmod +x "Start Bot.command"
#       After that, double-clicking "Start Bot.command" starts the bot.
# -----------------------------------------------------------------------------
