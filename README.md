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
than a flat 5%/10%, a trailing stop banks part of a fading move, entries
require price above its 50-day average, a cooldown prevents selling and
re-buying the same name in one cycle, and the scanner weights its signal
families by trailing information coefficient. Every one of these is a
`Config` flag and can be switched off.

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
