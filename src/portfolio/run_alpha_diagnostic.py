"""
run_alpha_diagnostic.py -- walk-forward LightGBM alpha on the point-in-time liquid universe:
out-of-sample rank-IC, and a simple alpha-ranked strategy against equal-weight with the same
universe, dates and costs. Saves the run, logs the trial and writes the dashboard.

Run: python -m src.portfolio.run_alpha_diagnostic [--top-n 50] [--horizon-td 252]
"""

import argparse

import numpy as np
import pandas as pd

from src.portfolio import alpha, artifacts, contrarian, reanalyze, visualize_portfolio
from src.portfolio.backtest import ONE_WAY_COST_DEFAULT, equal_weight_fn, make_alpha_weighted_fn, run_backtest
from src.portfolio.metrics import (
    excess_over_cdi_sharpe, full_report, information_ratio, newey_west_tstat, print_report,
)
from src.portfolio.panel import WINDOW_CHOICES, load_panel, window_bounds


def scoring_start(preds: pd.DataFrame, eval_start: pd.Timestamp | None) -> pd.Timestamp:
    """First date that counts. Before the first prediction the strategy IS equal-weight, and
    counting those dates would dilute every comparison with it. Training is not restricted."""
    if preds.empty:
        raise SystemExit("no rebalance date has enough purged training history")
    first_pred = preds["date"].min()
    start = first_pred if eval_start is None else max(first_pred, eval_start)
    print(f"  scoring from {start.date()} on (first prediction at {first_pred.date()})")
    return start


def report_ic(ic: pd.Series, horizon_td: int) -> None:
    print("\n=== Out-of-sample rank-IC ===")
    print(f"mean={ic.mean():.4f}  median={ic.median():.4f}  "
          f"fraction of dates with IC>0={float((ic > 0).mean()):.2f}  n_dates={ic.notna().sum()}")

    # Consecutive rebalances share most of their label window, so the naive t-stat overstates
    # significance. The lag comes from the calendar's own spacing.
    ic_dates = pd.Series(ic.dropna().index).sort_values()
    if len(ic_dates) < 2:
        print("(too few rank-IC dates in this window to compute a t-stat)")
        return
    gap_trading_days = ic_dates.diff().dt.days.median() * 252 / 365
    max_lag = max(0, round(horizon_td / gap_trading_days) - 1)
    naive_t = ic.mean() / (ic.std(ddof=1) / np.sqrt(ic.notna().sum()))
    print(f"naive t-stat={naive_t:.2f}  Newey-West t-stat (max_lag={max_lag}, ~{max_lag + 1} "
          f"overlapping periods/horizon)={newey_west_tstat(ic, max_lag=max_lag):.2f}")


def main(top_n: int, horizon_td: int, top_frac: float, hold_frac: float, use_exposure: bool,
         n_trials: int | None, window: str):
    run_config = {
        "top_n": top_n, "horizon_td": horizon_td, "top_frac": top_frac, "hold_frac": hold_frac,
        "use_exposure": use_exposure, "window": window,
    }
    truncate_end, eval_start = window_bounds(window)
    panel = load_panel(top_n, horizon_td, truncate_end=truncate_end)

    print(f"Walk-forward training/prediction across {len(panel.reb_dates)} rebalance dates...")
    preds = alpha.walk_forward_predict(panel.df, panel.reb_dates)
    start = scoring_start(preds, eval_start)
    ic = alpha.rank_ic(preds, panel.df)
    ic = ic[ic.index >= start]
    report_ic(ic, horizon_td)

    exposure_by_date = contrarian.smoothed_exposure(panel.df, panel.reb_dates) if use_exposure else None
    alpha_fn = make_alpha_weighted_fn(alpha.by_date(preds), top_frac=top_frac, hold_frac=hold_frac,
                                       exposure_by_date=exposure_by_date)

    print("\nRunning equal-weight and alpha-sort (same universe/dates/costs)...")
    eq_curve, eq_log = run_backtest(panel.prices, panel.cdi, panel.membership, equal_weight_fn)
    alpha_curve, alpha_log = run_backtest(panel.prices, panel.cdi, panel.membership, alpha_fn)
    eq_curve, alpha_curve = eq_curve[start:], alpha_curve[start:]
    eq_log, alpha_log = eq_log[eq_log["date"] >= start], alpha_log[alpha_log["date"] >= start]

    cdi_series = panel.cdi.set_index("trade_date")["cdi"]
    eq_returns, alpha_returns = eq_curve.pct_change().dropna(), alpha_curve.pct_change().dropna()

    artifacts.append_trial_log(run_config, {
        "excess_cdi_sharpe": excess_over_cdi_sharpe(alpha_returns, cdi_series),
        "info_ratio_vs_ew": information_ratio(alpha_returns, eq_returns),
        "rank_ic_mean": float(ic.mean()),
    })
    n_trials = n_trials or artifacts.count_trials()  # after logging, so this run counts itself

    print_report("Equal-weight baseline", full_report(eq_curve, eq_log, cdi_daily=cdi_series))
    overlay = ", contrarian cash overlay" if use_exposure else ""
    print_report(f"Alpha-sort (top {top_frac:.0%} buy / hold {hold_frac:.0%}{overlay})",
                 full_report(alpha_curve, alpha_log, cdi_daily=cdi_series, benchmark_returns=eq_returns,
                             n_trials=n_trials))

    run_path = artifacts.save_run(
        run_config,
        params={"model": alpha.model_params(), "embargo_days": alpha.DEFAULT_EMBARGO_DAYS,
                "one_way_cost": ONE_WAY_COST_DEFAULT, "scored_from": start.date(), "n_trials": n_trials},
        alpha_curve=alpha_curve, alpha_log=alpha_log, eq_curve=eq_curve, eq_log=eq_log,
        cdi_series=cdi_series, preds=preds, ic=ic)
    print(f"\nRun saved to {run_path}")
    reanalyze.main(run_path, n_trials=n_trials)
    visualize_portfolio.main(run_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--horizon-td", type=int, default=252)
    parser.add_argument("--top-frac", type=float, default=0.6, help="buy cutoff, e.g. 0.6 = top 60%%")
    parser.add_argument("--hold-frac", type=float, default=0.75,
                         help="no-trade band: an already-held name stays until it drops below this "
                              "looser cutoff, not just below --top-frac")
    parser.add_argument("--use-exposure", action="store_true",
                         help="scale weights by the contrarian overlay (smoothed earnings yield vs "
                              "SELIC), leaving the rest in cash")
    parser.add_argument("--n-trials", type=int,
                         help="configurations compared so far, for the deflated Sharpe "
                              "(default: counted from trials.csv)")
    parser.add_argument("--window", choices=WINDOW_CHOICES, default="full",
                         help="train/trainval TRUNCATE the input data (design-time blindness, for a "
                              "leak-free parameter search); test keeps training through the full "
                              "history, like production, but only scores the held-out tail")
    main(**vars(parser.parse_args()))
