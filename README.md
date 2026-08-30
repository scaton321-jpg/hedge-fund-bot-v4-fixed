# hedge-fund-bot-v4-fixed
Enterprise Hedge Fund Trading Bot v4 - Fixed version with robustness improvements, data leakage fixes, and production-grade error handling

## Quick start

`MyTradingBot.py` is the all-in-one edition (v6.7): the whole engine, an
interactive menu, and the Interactive Brokers live trader in a single file.

```
python MyTradingBot.py            # interactive menu
python MyTradingBot.py analyze    # signal-by-signal breakdown
python MyTradingBot.py scan       # scanner backtest
python MyTradingBot.py bench      # A/B the v6.8 exit rules vs the old ones
python MyTradingBot.py backtest   # portfolio (HRP) backtest
python MyTradingBot.py validate   # walk-forward validation
python MyTradingBot.py check      # diagnose the IB connection
python MyTradingBot.py live       # trade via Interactive Brokers
```

Choose your stocks by editing `MY_STOCKS` at the top of the file, or by
creating `my_stocks.txt` in the same folder (one ticker per line; the file
overrides `MY_STOCKS`). Missing Python packages are installed on first run.

Runtime files the bot writes — `hedge_fund_bot.log`, `bot_state.json`,
`trade_history.csv`, and the `price_cache/` folder — are gitignored.

**Disclaimer:** educational software, not financial advice. Backtests do not
predict future results. Paper-trade extensively before risking real money.

## v6.8 notes

**Backtest numbers changed, and older ones were wrong.** The scanner
backtest previously reported returns gross of commission and slippage — the
costs were calculated but never applied to the reported series. They now
are, so v6.8 prints lower figures than v6.7 did on identical data. Stops and
targets are also evaluated against the session high and low rather than the
close, because that is how the broker-resting bracket behaves; this too
makes results worse and more truthful.

**Trade rules.** Stops and targets now scale with each symbol's ATR rather
than a flat 5%/10%, and a one-day cooldown prevents selling a name and
buying it straight back in the same cycle. Four further ideas — a trailing
stop, exit hysteresis, a 50-day trend filter on entries, and IC-weighted
signal families — are implemented but **off by default**: in the author's
A/B across three simulated markets they moved win rate around without
consistently improving profit per trade. Each is a one-line `Config` flag;
`bench` tells you whether they help on your data.

**Before trusting any of it, run the A/B on your own stocks:**

```
python MyTradingBot.py bench NVDA AMD AVGO MU INTC
```

It runs the scanner five times over the same history — old rules, then each
change layered on — and prints trades, win rate, expectancy, profit factor,
Sharpe and drawdown side by side. Read expectancy (average profit per
trade) first: a strategy can lift its win rate while losing more money, by
taking profits early and letting losses run. These rules were chosen on
trading-structure grounds and verified for correct mechanics against
simulated data; they have **not** been validated on real market history by
the author.

For reference, the A/B on three simulated markets (8 symbols, ~6 years,
11bps/side) gave, averaged across runs:

| variant | win rate | expectancy/trade | profit factor |
|---|---|---|---|
| old fixed 5%/10% rules | 42.5% | +0.29% | 1.11 |
| **v6.8 defaults (ATR-scaled exits)** | **50.6%** | **+0.66%** | **1.24** |
| + trailing stop | 51.5% | +0.42% | 1.16 |
| + trend filter | 53.5% | +0.49% | 1.18 |
| + adaptive weights | 54.5% | +0.47% | 1.17 |

The defaults beat the old rules on win rate, profit per trade, profit
factor and maximum drawdown in every one of the three runs; none of the
optional extras managed that. The extras bought win rate by giving up
profit per trade, which is the trade this bot tries not to make for you. Simulated
data is weak evidence — treat the table as a demonstration that the
machinery works, not as a forecast.
