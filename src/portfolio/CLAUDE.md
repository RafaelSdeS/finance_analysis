# Stage 3: portfolio construction (BR only, research)

Needs a built `ml_dataset.parquet`. Commands are in the root `CLAUDE.md`.

**Status:** no alpha. The signal reported before 2026-12-23 was lookahead in the liquid universe, and the 0.033 rank-IC after it was
lookahead in the labels. Corrected (2026-12-25): rank-IC -0.03 with a Newey-West t of -1.1. The sort returns 6.9% a year, equal-weight
6.3%, BOVA11 8.1% and CDI 9.9%; every optimizer setting does worse. Changing two columns of one ticker moves the sort by 0.6
points a year, so differences of that size mean nothing. Read the two banners in `docs/PORTFOLIO_IMPROVEMENT_PLAN.md` before quoting any return or Sharpe: parameters
were picked by reading the full sample. "Ship equal-weight, keep this as research" is an accepted outcome.

| File | Purpose |
|---|---|
| `panel.py` | `load_panel()`: features, universe and label for every driver; `window_bounds()`, `reference_curves()` |
| `universe.py` | point-in-time top-N membership, over Stage 2's `build_top50_universe.py` |
| `features.py` | the model's column keep-list, checked against `LOOKAHEAD_TAINTED_COLS` |
| `labels.py` | `forward_excess_return()`: forward H-day return over CDI |
| `alpha.py` | LightGBM, walk-forward, purged and embargoed |
| `risk.py` | Ledoit-Wolf covariance plus the cash row |
| `optimizer.py` | convex program: alpha, risk aversion and turnover cost, with an exposure cap |
| `contrarian.py` | cash/equity overlay: one economic rule, not learned (too few crises to fit one) |
| `pipeline.py` | joins alpha, risk and optimizer into one `weights_fn` |
| `backtest.py` | `run_backtest()` and `make_alpha_weighted_fn()`; weights drift between rebalances on purpose |
| `metrics.py` | `full_report()`: Sharpe, deflated Sharpe, drawdown, turnover, regimes |
| `artifacts.py` | saves runs to `artifacts/backtests/`; `trials.csv` counts configurations for the deflated Sharpe |

- **Labels and prices come from the whole panel; only the training rows are cut to the universe.** Cutting first makes a
  252-row window skip the years a stock spent outside the top 50. `label_close` is the date each label became known, and the
  purge uses it.
- The drivers score from the first prediction on. `run_full_backtest` draws every cost and optimizer setting from one set of
  predictions; `--use-exposure` turns the contrarian overlay on in either driver.
- A saved run (`artifacts/backtests/<timestamp>_<config>/`) holds the commit, dataset, versions, predictions and curves.
  `reanalyze` and `visualize_portfolio` read it and never retrain.
- `forward_excess_return(terminal_events=None)` treats a dead ticker as missing instead of paid out. Drivers go
  through `load_panel()`, which passes the events.
- `alpha.DEFAULT_N_ESTIMATORS` is 50 because more trees gave a worse out-of-sample IC. Don't override it per caller.
- Every configuration you compare counts as a trial. Log it, or the deflated Sharpe lies.
- Runs from before 2026-12-23 are not exactly reproducible: ties in the predicted alpha were broken at random, worth about
  0.2 points of annual return between runs.
