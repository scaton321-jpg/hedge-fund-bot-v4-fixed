# hedge-fund-bot-v4

A systematic, cross-sectional equity trading bot: research pipeline, backtester,
risk engine and paper execution, built so that the research numbers and the
simulated P&L are produced by the same leakage-safe machinery.

The emphasis is on the parts that are usually wrong. A strategy that looks
excellent because the backtest quietly used tomorrow's prices is not a strategy;
it is a bug with a Sharpe ratio. Most of the design effort here goes into making
that class of mistake structurally difficult, and into failing loudly rather
than trading on bad data.

---

## Quick start

```bash
pip install -e ".[dev]"

hedgefund -c config/default.yaml research                  # walk-forward scores
hedgefund -c config/default.yaml backtest --out runs/demo  # research + backtest
hedgefund -c config/default.yaml signals                   # today's target book
hedgefund -c config/default.yaml validate-config           # check config, print it
pytest                                                     # 184 tests
```

Out of the box everything runs against a built-in synthetic market generator,
so there is no vendor account, API key or network access required.

Example run on the shipped config (10 years, 30 synthetic names, costs charged):

```
walk-forward: 14 folds, mean fold IC 0.0384

backtest (out-of-sample only)
  total_return           67.45%      max_drawdown           -8.46%
  cagr                    6.81%      calmar                   0.80
  ann_volatility          5.05%      hit_rate               52.51%
  sharpe                   1.33      turnover                16.61
  sortino                  1.39      traded_from        2017-06-08
```

**Read that table as a demonstration that the pipeline works end to end, not as
a return forecast.** It is simulated data whose predictable component was put
there on purpose. See [Honest limitations](#honest-limitations).

---

## How the pieces fit

```
data ──▶ features ──▶ labels ──▶ purged walk-forward CV ──▶ model
                                                              │
                                             out-of-sample predictions
                                                              │
                                                              ▼
                                   portfolio construction ──▶ risk ──▶ execution
```

| Module | Responsibility |
| --- | --- |
| `config.py` | Typed config from YAML + env, validated before anything runs |
| `data/` | Providers, OHLCV validation, alignment, read-through cache |
| `features.py` | Point-in-time features, one explicit lag boundary |
| `labels.py` | Forward returns plus the time each label became observable |
| `validation.py` | Purged, embargoed walk-forward splitter |
| `model.py` | scikit-learn wrapper that refuses to leak or guess |
| `research.py` | Dataset assembly, walk-forward loop, IC scoring |
| `portfolio.py` | Scores → weights under gross/net/per-name/vol constraints |
| `risk.py` | Drawdown, daily-loss, leverage limits and the kill switch |
| `execution/` | Order types, broker interface, paper broker with costs |
| `backtest.py` | Event-driven loop with next-bar execution |
| `metrics.py` | Performance statistics that decline to flatter short samples |
| `state.py` | Crash-safe position persistence |

---

## Not leaking: the four places it would happen

Look-ahead bias does not arrive as one dramatic bug. It arrives as four small,
individually reasonable-looking decisions.

**1. Features that can see the bar they trade on.**
Every feature panel is built with backward-looking operations and then passed
through a *single* shift in `build_features`:

```python
lagged = {name: panel.shift(cfg.lag) for name, panel in panels.items()}
```

One place to audit, one place to get wrong. `features.lag` must be ≥ 1, enforced
in config validation and again at build time. `tests/test_leakage.py` checks the
property empirically: rebuild the features on truncated history, or corrupt the
last 60 bars, and every earlier row must come out bit-for-bit identical.

**2. Labels that are not yet knowable.**
A label stamped at bar *t* is realised over `(t, t+horizon]`, so it is not
observable until `t+horizon`. `build_labels` returns that realisation time
alongside the target, and everything downstream uses it rather than assuming.

**3. Cross-validation that overlaps.**
`PurgedWalkForward` trains only on the past, then **purges** training samples
whose label realises on or after the first test bar, then **embargoes** a
further `embargo_bars` to account for serial correlation. Purge and embargo
compose rather than one masking the other, so the gap between the last training
bar and the first test bar is exactly `horizon + embargo + 1` bars — asserted in
the tests. Every fold is re-verified at runtime by `verify_split`, which raises
`LeakageError` rather than returning a suspicious fold.

**4. Backtests that fill on the signal bar.**
The event loop executes yesterday's orders at today's open, *then* marks the
book, *then* generates new orders. There is no code path where a decision and
its own fill share a bar. `test_every_fill_happens_at_the_next_bars_open` checks
this fill by fill, reconstructing the implied open price from each fill.

There is also a positive control. `test_the_harness_would_notice_if_a_leak_were_introduced`
feeds the model the answer as an extra feature and asserts the score goes above
0.9. Without it, a mean IC near zero is ambiguous — it could mean an honest weak
signal or a scoring bug that reports zero no matter what.

---

## Failing loudly

- **Config**: unknown keys are rejected, not ignored. A typo'd `max_drawdwon`
  raises instead of silently leaving you with no drawdown limit.
- **Data**: duplicate timestamps, non-monotonic indexes, non-positive prices,
  negative volume, `high < close`, infinities and excessive gaps all raise
  `DataValidationError`. Forward fills are bounded by `max_stale_bars` and never
  extend past a symbol's own observed range.
- **Risk**: fail-closed. Unknown equity, an unreadable kill-switch file, or a
  breached drawdown limit all stop trading. A hard breach latches; clearing it is
  a deliberate human action.
- **Execution**: deterministic `client_order_id` per order, so a retry after a
  timeout cannot open the position twice. Slippage always works against the
  order, size is capped as a share of bar volume, and a rejected name does not
  abandon the rest of the rebalance.
- **State**: written to a temp file, fsynced, atomically renamed. A process
  killed mid-write leaves the old state or the new one, never a truncated file
  that loads as a plausible-looking wrong position book.
- **Model**: rows with missing features get a `NaN` prediction rather than an
  imputed guess, so a data outage shows up as "no signal" instead of a
  spurious position. Feature column order is pinned at fit time.
- **I/O**: retries use exponential backoff with full jitter; a circuit breaker
  fails fast once a vendor is clearly down.

---

## Configuration

`config/default.yaml` is the reference; every key maps to a field in
`hedgefund.config` and is type-checked on load. Override anything from the
environment:

```bash
HEDGEFUND__PORTFOLIO__TARGET_VOL=0.15 hedgefund backtest
```

Notable knobs:

| Key | Meaning |
| --- | --- |
| `features.lag` | Bars between the data a feature sees and the bar it trades on (≥ 1) |
| `labels.horizon` | Forward-return horizon; also drives CV purging |
| `cv.embargo_bars` | Buffer *on top of* purging |
| `portfolio.target_vol` | Annualised volatility target |
| `portfolio.max_gross` / `max_net` / `max_weight` | Exposure caps, applied in that order |
| `risk.max_drawdown` | Hard halt threshold |
| `execution.mode` + `allow_live` | Live orders require **both** to be set |

---

## Using real data

Drop per-symbol CSVs into `data/` as `{SYMBOL}.csv` with a date column plus
`open, high, low, close, volume`, then set `data.provider: csv`. An `adj_close`
column, if present, is used to back-adjust OHLC so splits and dividends do not
appear as returns.

To add a vendor, implement one method:

```python
class MyProvider:
    def fetch(self, symbols, start, end) -> dict[str, pd.DataFrame]: ...
```

and register it in `hedgefund/data/__init__.py`. Validation and caching are
applied for you.

---

## Honest limitations

Worth being direct about, because these are the things that separate this from
something you would put capital behind:

- **The default results are on synthetic data.** The generator deliberately
  embeds a predictable component so the pipeline is demonstrable. Real markets
  do not come with one. Point it at real data before believing any number here.
- **There is no live broker.** `execution/` defines the interface and ships a
  paper implementation. Live trading requires implementing `Broker` against a
  real venue, and even then `execution.mode: live` plus `allow_live: true` are
  two separate switches on purpose.
- **The cost model is a simplification.** Fixed basis-point commission and
  slippage plus a participation cap. It does not model spread dynamics, market
  impact that scales with size, borrow costs and availability for shorts,
  overnight financing, or partial fills across bars.
- **Realised volatility lands below the target** in the shipped config, because
  the 1.0 gross cap binds before the volatility scaler reaches 10%. That is the
  intended precedence — the hard cap wins — but it means `target_vol` is not
  achieved. Raise `max_gross` if you want the scaler to bind instead.
- **The universe is static.** No survivorship-bias handling, no index
  reconstitution, no delisting logic. Cross-sectional ranking on a survivorship-
  biased universe is its own flavour of look-ahead.
- **Single frequency, single asset class.** Daily bars, long/short cash equities.
- **Cross-sectional breadth matters.** On ten names the daily cross-section is
  mostly noise and the walk-forward IC collapses to zero. The default universe is
  thirty for that reason.

---

## Testing

```bash
pytest                       # 184 tests
pytest tests/test_leakage.py # the ones that matter
```

The leakage tests are worth reading before changing anything in `features.py`,
`labels.py`, `validation.py` or `backtest.py`. They are written as invariants
rather than snapshots, so they should survive honest refactors and fail on
dishonest ones.

---

## Licence

No licence file is included; add one before distributing.
