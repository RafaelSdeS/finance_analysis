"""
run_alpha_diagnostic.py -- walk-forward LightGBM alpha on the point-in-time liquid universe:
out-of-sample rank-IC, and a simple alpha-ranked strategy against equal-weight with the same
universe, dates and costs.

Run: python -m src.portfolio.run_alpha_diagnostic [--top-n 50] [--horizon-td 252]
"""

import argparse

import numpy as np
import pandas as pd

from src.portfolio import alpha, artifacts, contrarian
from src.portfolio.backtest import equal_weight_fn, make_alpha_weighted_fn, run_backtest
from src.portfolio.metrics import (
    deflated_sharpe_ratio, excess_over_cdi_sharpe, full_report, information_ratio,
    newey_west_tstat, print_report,
)
from src.portfolio.panel import WINDOW_CHOICES, load_panel, reference_curves, window_bounds
from src.portfolio.visualize_portfolio import build_dashboard, save_dashboard

# Fundamentals don't exist before this date, so earlier predictions come from price features
# alone. Results are also reported separately for each side of it.
FUNDAMENTALS_COVERAGE_START = pd.Timestamp("2011-01-31")


def main(top_n: int = 50, horizon_td: int = 252, top_frac: float = 0.6, hold_frac: float = 0.75,
         use_exposure: bool = False, n_trials: int = 16, window: str = "full"):
    truncate_end, eval_start = window_bounds(window)

    # net_income/market_cap/reference_date aren't model features but the contrarian
    # exposure signal needs them.
    df, membership, reb_dates = load_panel(
        top_n, horizon_td, extra_cols=["net_income", "market_cap", "reference_date"],
        truncate_end=truncate_end)

    print(f"Walk-forward training/prediction across {len(reb_dates)} rebalance dates...")
    preds = alpha.walk_forward_predict(df, reb_dates, horizon_td=horizon_td)
    print(f"  {preds['date'].nunique()} dates produced a prediction "
          f"(first {len(reb_dates) - preds['date'].nunique()} skipped -- not enough training history yet)")

    # Before the first prediction the strategy IS equal-weight, and counting those dates would
    # dilute every comparison with it.
    first_pred_date = preds["date"].min() if not preds.empty else None
    floors = [d for d in (eval_start, first_pred_date) if d is not None]
    restrict_start = max(floors) if floors else None
    if first_pred_date is not None and (eval_start is None or first_pred_date > eval_start):
        print(f"  first real prediction at {first_pred_date.date()} -- metrics restricted from "
              f"there (pre-prediction dates are an EW clone by construction, not strategy skill)")

    ic = alpha.rank_ic(preds, df)
    if restrict_start is not None:
        ic = ic[ic.index >= restrict_start]
        print(f"  rank-IC restricted to dates >= {restrict_start.date()}")
    print("\n=== Out-of-sample rank-IC ===")
    print(f"mean={ic.mean():.4f}  median={ic.median():.4f}  "
          f"fraction of dates with IC>0={float((ic > 0).mean()):.2f}  n_dates={ic.notna().sum()}")

    ic_pre = ic[ic.index < FUNDAMENTALS_COVERAGE_START]
    ic_post = ic[ic.index >= FUNDAMENTALS_COVERAGE_START]
    if len(ic_pre) and len(ic_post):
        print(f"  pre-{FUNDAMENTALS_COVERAGE_START.date()} (price-only features): "
              f"mean={ic_pre.mean():.4f}  n_dates={ic_pre.notna().sum()}")
        print(f"  post-{FUNDAMENTALS_COVERAGE_START.date()} (fundamentals available): "
              f"mean={ic_post.mean():.4f}  n_dates={ic_post.notna().sum()}")

    # Consecutive rebalances share most of their label window, so the naive t-stat overstates
    # significance. The lag comes from the calendar's own spacing.
    ic_dates = pd.Series(ic.dropna().index).sort_values()
    if len(ic_dates) < 2:
        print("(too few rank-IC dates in this window to compute a t-stat)")
    else:
        median_gap_days = ic_dates.diff().dt.days.median()
        gap_trading_days = median_gap_days * 252 / 365
        max_lag = max(0, round(horizon_td / gap_trading_days) - 1)
        naive_t = ic.mean() / (ic.std(ddof=1) / np.sqrt(ic.notna().sum()))
        nw_t = newey_west_tstat(ic, max_lag=max_lag)
        print(f"naive t-stat={naive_t:.2f}  Newey-West t-stat (max_lag={max_lag}, ~{max_lag + 1} "
              f"overlapping periods/horizon)={nw_t:.2f}")

    preds_by_date = {
        d: g.set_index("ticker")["alpha"].to_dict() for d, g in preds.groupby("date")
    }

    exposure_by_date = None
    exposure_label = ""
    if use_exposure:
        print("Computing contrarian equity exposure (smoothed earnings yield vs SELIC)...")
        df = contrarian.add_smoothed_earnings_yield(df)
        exposure_by_date = contrarian.equity_exposure(df, reb_dates, col=contrarian.SMOOTHED_SIGNAL_COL)
        exp = pd.Series(exposure_by_date)
        print(f"  exposure: {exp.min():.0%}..{exp.max():.0%} (median {exp.median():.0%}) "
              f"across {len(exp)} rebalances")
        exposure_label = ", contrarian cash overlay"

    alpha_fn = make_alpha_weighted_fn(preds_by_date, top_frac=top_frac, hold_frac=hold_frac,
                                       exposure_by_date=exposure_by_date)

    cdi = df[["trade_date", "cdi"]].drop_duplicates().sort_values("trade_date")
    prices = df[["ticker", "trade_date", "adj_close"]]

    print("\nRunning equal-weight baseline (same universe/dates/costs)...")
    eq_curve, eq_log = run_backtest(prices, cdi, membership, equal_weight_fn)
    print(f"Running alpha-sort (honest baseline bar: top {top_frac:.0%} buy / "
          f"hold to {hold_frac:.0%}, equal-weight{exposure_label})...")
    alpha_curve, alpha_log = run_backtest(prices, cdi, membership, alpha_fn)

    if restrict_start is not None:
        n_before = len(alpha_curve)
        eq_curve = eq_curve[eq_curve.index >= restrict_start]
        eq_log = eq_log[eq_log["date"] >= restrict_start]
        alpha_curve = alpha_curve[alpha_curve.index >= restrict_start]
        alpha_log = alpha_log[alpha_log["date"] >= restrict_start]
        print(f"  evaluation restricted to dates >= {restrict_start.date()} "
              f"({len(alpha_curve)} of {n_before} days) -- training was NOT restricted, only "
              f"which dates get scored (the model trained continuously through the full history, "
              f"exactly as it would in production)")

    cdi_series = cdi.set_index("trade_date")["cdi"]
    eq_returns = eq_curve.pct_change().dropna()
    print_report("Equal-weight baseline", full_report(eq_curve, eq_log, cdi_daily=cdi_series))
    print_report(f"Alpha-sort (top {top_frac:.0%} buy / hold {hold_frac:.0%}{exposure_label})",
                 full_report(alpha_curve, alpha_log, cdi_daily=cdi_series, benchmark_returns=eq_returns,
                             n_trials=n_trials))

    active_all = (alpha_curve.pct_change() - eq_returns).dropna()
    active_pre = active_all[active_all.index < FUNDAMENTALS_COVERAGE_START]
    active_post = active_all[active_all.index >= FUNDAMENTALS_COVERAGE_START]
    if len(active_pre) and len(active_post):
        print(f"\n  active-return-vs-EW, pre-{FUNDAMENTALS_COVERAGE_START.date()}: "
              f"ann.mean={active_pre.mean() * 252:.2%}  n_days={len(active_pre)}")
        print(f"  active-return-vs-EW, post-{FUNDAMENTALS_COVERAGE_START.date()}: "
              f"ann.mean={active_post.mean() * 252:.2%}  n_days={len(active_post)}")
    # Deflate excess-CDI returns, not raw ones: with a positive drift over 26 years almost
    # anything beats zero. n_trials=1 asks "is the edge real?"; the honest count asks "does it
    # survive having tried that many configurations?". The other values show the sensitivity.
    alpha_excess_cdi = (alpha_curve.pct_change() - cdi_series.reindex(alpha_curve.index).ffill() / 100).dropna()
    print(f"\n  Deflated Sharpe (on excess-CDI returns) sensitivity to n_trials estimate "
          f"({n_trials} counted from PLAN sweeps):")
    for nt in sorted({1, n_trials, 20, 25}):
        print(f"    n_trials={nt:<4}{deflated_sharpe_ratio(alpha_excess_cdi, n_trials=nt):>10.3f}")

    # Same check against equal-weight, which removes the market exposure both share.
    alpha_active_vs_ew = (alpha_curve.pct_change() - eq_returns).dropna()
    print(f"\n  Deflated Sharpe (on active-return-vs-EW) sensitivity to n_trials estimate "
          f"({n_trials} counted from PLAN sweeps):")
    for nt in sorted({1, n_trials, 20, 25}):
        print(f"    n_trials={nt:<4}{deflated_sharpe_ratio(alpha_active_vs_ew, n_trials=nt):>10.3f}")

    # Saved so the run can be re-analyzed without retraining. The trial log keeps n_trials a
    # counted fact.
    run_config = {
        "top_n": top_n, "horizon_td": horizon_td, "top_frac": top_frac, "hold_frac": hold_frac,
        "use_exposure": use_exposure, "window": window,
    }
    run_path = artifacts.save_run(run_config, alpha_curve=alpha_curve, alpha_log=alpha_log,
                                   eq_curve=eq_curve, eq_log=eq_log, cdi_series=cdi_series)
    print(f"\nRun artifacts saved to {run_path}")
    artifacts.append_trial_log(run_config, {
        "excess_cdi_sharpe": excess_over_cdi_sharpe(alpha_curve.pct_change().dropna(), cdi_series),
        "info_ratio_vs_ew": information_ratio(alpha_curve.pct_change().dropna(), eq_returns),
        "rank_ic_mean": float(ic.mean()),
    })

    print("\nBuilding dashboard...")
    bova_curve, cdi_only_curve = reference_curves(alpha_curve.index, cdi)
    fig = build_dashboard(alpha_curve, alpha_log, eq_curve, bova_curve, cdi_only_curve, top_frac, hold_frac)
    path = save_dashboard(fig)
    print(f"Dashboard saved to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--horizon-td", type=int, default=252)
    parser.add_argument("--top-frac", type=float, default=0.6,
                         help="buy cutoff, e.g. 0.6 = top 60%% (2026-07-25 sweep: strictly beats 0.5 "
                              "on every metric -- see PORTFOLIO_IMPROVEMENT_PLAN.md)")
    parser.add_argument("--hold-frac", type=float, default=0.75,
                         help="no-trade band: an already-held name stays until it drops below this "
                              "looser cutoff, not just below --top-frac")
    parser.add_argument("--use-exposure", action="store_true",
                         help="scale weights by contrarian.equity_exposure() (smoothed earnings yield "
                              "vs SELIC), leaving the residual in cash -- off by default, this strategy "
                              "is a pure stock-picker unless opted in (plan Phase 3.1c)")
    parser.add_argument("--n-trials", type=int, default=16,
                         help="count of distinct configs compared across all Phase 1/3 sweeps before "
                              "picking top_frac/hold_frac/the overlay -- corrects deflated Sharpe for "
                              "that selection bias (2026-07-26 methodology check, see PLAN)")
    parser.add_argument("--window", choices=WINDOW_CHOICES, default="full",
                         help="train/trainval TRUNCATE the input data (design-time blindness, for a "
                              "leak-free parameter search); test does NOT truncate training (the model "
                              "keeps learning through the full history, like production) but restricts "
                              "which dates get SCORED to the held-out tail; full (default) is today's "
                              "original unrestricted behavior (plan Phase V.0c)")
    args = parser.parse_args()
    main(top_n=args.top_n, horizon_td=args.horizon_td, top_frac=args.top_frac, hold_frac=args.hold_frac,
         use_exposure=args.use_exposure, n_trials=args.n_trials, window=args.window)
