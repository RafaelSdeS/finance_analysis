# Stage 3: portfolio construction (BR only, research)

Needs a built `ml_dataset.parquet`. Commands are in the root `CLAUDE.md`.

**Status:** no alpha signal. The one reported before 2026-12-23 came from lookahead in the liquid universe
(rank-IC 0.048, now 0.003), and equal-weight itself trails BOVA11 and CDI since 2011. Judge results from 2011 on: older
prices have fake 100x jumps that inflate return and Sharpe. Read the two banners in `docs/PORTFOLIO_IMPROVEMENT_PLAN.md` before quoting any return or Sharpe: parameters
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

- `forward_excess_return(terminal_events=None)` treats a dead ticker as missing instead of paid out. Drivers go
  through `load_panel()`, which passes the events.
- `alpha.DEFAULT_N_ESTIMATORS` is 50 because more trees gave a worse out-of-sample IC. Don't override it per caller.
- Every configuration you compare counts as a trial. Log it, or the deflated Sharpe lies.
- Runs from before 2026-12-23 are not exactly reproducible: ties in the predicted alpha were broken at random, worth about
  0.2 points of annual return between runs.
