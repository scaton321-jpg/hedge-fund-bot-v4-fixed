# hedge-fund-bot-v4-fixed
Enterprise Hedge Fund Trading Bot v4 - Fixed version with robustness improvements, data leakage fixes, and production-grade error handling

## Quick start

`MyTradingBot.py` is the all-in-one edition (v6.7): the whole engine, an
interactive menu, and the Interactive Brokers live trader in a single file.

```
python MyTradingBot.py            # interactive menu
python MyTradingBot.py analyze    # signal-by-signal breakdown
python MyTradingBot.py scan       # scanner backtest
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
