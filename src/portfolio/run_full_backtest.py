"""
run_full_backtest.py -- the full pipeline (alpha -> covariance -> optimizer) through the backtest
harness, with a cost-sensitivity sweep, vs. equal-weight, BOVA11 and CDI.

Run: python -m src.portfolio.run_full_backtest [--top-n 50] [--horizon-td 252] [--rebalance-freq Q]
    [--lam 5.0] [--c2 2.0] [--shrink-factor 0.3]

--lam/--c2/--shrink-factor set a more conservative candidate (more risk aversion, a turnover
penalty, alpha shrunk toward 0), printed after the sweep at the real 0.03% fee. Compare it with
the sweep's first row. The defaults are an order-of-magnitude guess, not tuned.
"""

import argparse

import pandas as pd

from src.portfolio import alpha, contrarian
from src.portfolio.backtest import equal_weight_fn, run_backtest
from src.portfolio.metrics import CRISIS_WINDOWS, active_return_report, full_report, print_regime_slices, print_report
from src.portfolio.panel import load_panel, reference_curves
from src.portfolio.pipeline import make_full_weights_fn

ONE_WAY_COST_SWEEP = [0.0003, 0.0015, 0.003]  # 0.03% floor -> 0.15% -> 0.3%
_NO_REBALANCE_LOG = pd.DataFrame({"turnover": [0.0]})


def main(top_n: int = 50, horizon_td: int = 252, rebalance_freq: str = "Q",
         lam: float = 5.0, c2: float = 2.0, shrink_factor: float = 0.3):
    df, membership, reb_dates = load_panel(top_n, horizon_td, rebalance_freq=rebalance_freq)
    # Measured from the calendar, so it is right for any rebalance_freq. The metrics default to 4
    # per year, which would under-annualize turnover for monthly runs.
    years_spanned = (reb_dates.max() - reb_dates.min()).days / 365.25
    rebalances_per_year = (len(reb_dates) - 1) / years_spanned
    print(f"  measured {rebalances_per_year:.1f} rebalances/year from the membership calendar")
    print(f"Walk-forward alpha training/prediction across {len(reb_dates)} rebalance dates "
          "(reused unchanged across the cost sweep below -- alpha doesn't depend on cost)...")
    preds = alpha.walk_forward_predict(df, reb_dates, horizon_td=horizon_td)  # n_estimators: alpha.DEFAULT_N_ESTIMATORS
    preds_by_date = {d: g.set_index("ticker")["alpha"].to_dict() for d, g in preds.groupby("date")}
    print(f"  {len(preds_by_date)} dates produced a prediction")

    # Contrarian equity-vs-CDI cap. Independent of cost, so computed once for the whole sweep.
    exposure_by_date = contrarian.equity_exposure(df, reb_dates)
    _exp = pd.Series(exposure_by_date)
    print(f"  contrarian exposure: {_exp.min():.0%}..{_exp.max():.0%} equity "
          f"(median {_exp.median():.0%}) across {len(_exp)} rebalances")

    prices = df[["ticker", "trade_date", "adj_close"]]
    price_wide = prices.pivot(index="trade_date", columns="ticker", values="adj_close")  # NOT ffilled -- see pipeline.py
    cdi = df[["trade_date", "cdi"]].drop_duplicates().sort_values("trade_date")
    cdi_daily = cdi.set_index("trade_date")["cdi"]  # excess-over-CDI Sharpe (plan Phase 0.1)
    selic_daily = (df[["trade_date", "selic"]].drop_duplicates().sort_values("trade_date")
                   .set_index("trade_date")["selic"])

    print("\nRunning equal-weight baseline...")
    eq_curve, eq_log = run_backtest(prices, cdi, membership, equal_weight_fn)
    eq_returns = eq_curve.pct_change().dropna()

    print("Loading BOVA11 / 100% CDI baselines...")
    bova_curve, cdi_only_curve = reference_curves(eq_curve.index, cdi)

    print_report("Equal-weight baseline", full_report(
        eq_curve, eq_log, selic_daily=selic_daily, cdi_daily=cdi_daily, rebalances_per_year=rebalances_per_year))
    print_report("BOVA11 buy-and-hold", full_report(bova_curve, _NO_REBALANCE_LOG, selic_daily=selic_daily, cdi_daily=cdi_daily))
    print_report("100% CDI", full_report(cdi_only_curve, _NO_REBALANCE_LOG, selic_daily=selic_daily, cdi_daily=cdi_daily))

    # Check the overlay's timing before trusting its numbers: exposure should rise near crisis
    # troughs and fall near market highs.
    print("\n" + "=" * 60)
    print("Layer 2 sanity check: contrarian exposure vs BOVA11 drawdown, by regime")
    print("=" * 60)
    exp_series = pd.Series(exposure_by_date).sort_index()
    bova_dd = (bova_curve / bova_curve.cummax() - 1).reindex(exp_series.index, method="ffill")
    print(f"  overall mean exposure: {exp_series.mean():.1%}  (band is 50-100%)")
    for crisis_name, (start, end) in CRISIS_WINDOWS.items():
        window = exp_series[(exp_series.index >= start) & (exp_series.index <= end)]
        if len(window):
            print(f"  {crisis_name:<20} mean={window.mean():.1%}  min={window.min():.1%}  "
                  f"max={window.max():.1%}  n={len(window)}   <- want HIGH (buying the cannons)")
    near_ath = bova_dd >= -0.01
    if near_ath.any():
        print(f"  {'near BOVA11 all-time-highs':<20} mean={exp_series[near_ath].mean():.1%}  "
              f"n={int(near_ath.sum())}   <- want LOW (selling at the violins)")

    print("\n" + "=" * 60)
    print("Full pipeline (alpha -> Sigma -> optimizer): cost-sensitivity curve")
    print("=" * 60)
    for c1 in ONE_WAY_COST_SWEEP:
        weights_fn = make_full_weights_fn(preds_by_date, price_wide, sigma_window=252,
                                           horizon_td=horizon_td, c1=c1, lam=1.0, w_max=0.1,
                                           exposure_by_date=exposure_by_date)
        curve, log = run_backtest(prices, cdi, membership, weights_fn, one_way_cost=c1)
        report = full_report(curve, log, selic_daily=selic_daily, cdi_daily=cdi_daily,
                              benchmark_returns=eq_returns, rebalances_per_year=rebalances_per_year)
        print_report(f"one-way c1={c1:.4%} (round-trip {2 * c1:.4%})", report)

        # Plan Phase 0.3: active return vs equal-weight, by regime -- is the
        # extra machinery (alpha+optimizer+overlay) adding anything, and where.
        active_slices = active_return_report(curve.pct_change().dropna(), eq_returns, selic_daily)
        print("  Active return vs equal-weight, by regime:")
        print_regime_slices(active_slices)

    print("\n" + "=" * 60)
    print("Phase 1 boring candidate: turnover control + alpha shrinkage")
    print("=" * 60)
    print(f"  lam={lam}  c2={c2}  shrink_factor={shrink_factor}  (vs Phase 0's lam=1.0 c2=0.0 "
          f"shrink=0.0 -- compare against the 'c1=0.0300%' row above, same true cost)")
    boring_c1 = ONE_WAY_COST_SWEEP[0]
    boring_weights_fn = make_full_weights_fn(preds_by_date, price_wide, sigma_window=252,
                                              horizon_td=horizon_td, c1=boring_c1, lam=lam, c2=c2,
                                              w_max=0.1, exposure_by_date=exposure_by_date,
                                              shrink_factor=shrink_factor)
    boring_curve, boring_log = run_backtest(prices, cdi, membership, boring_weights_fn, one_way_cost=boring_c1)
    boring_report = full_report(boring_curve, boring_log, selic_daily=selic_daily, cdi_daily=cdi_daily,
                                 benchmark_returns=eq_returns, rebalances_per_year=rebalances_per_year)
    print_report("Boring candidate (Phase 1.2/1.3)", boring_report)
    boring_active = active_return_report(boring_curve.pct_change().dropna(), eq_returns, selic_daily)
    print("  Active return vs equal-weight, by regime:")
    print_regime_slices(boring_active)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--horizon-td", type=int, default=252)
    parser.add_argument("--rebalance-freq", type=str, default="Q",
                         help="pandas period alias, e.g. Q (quarterly) or M (monthly)")
    parser.add_argument("--lam", type=float, default=5.0, help="Phase 1.2 boring-candidate risk aversion")
    parser.add_argument("--c2", type=float, default=2.0, help="Phase 1.2 boring-candidate quadratic turnover penalty")
    parser.add_argument("--shrink-factor", type=float, default=0.3,
                         help="Phase 1.3 boring-candidate alpha shrinkage toward 0, in [0, 1]")
    args = parser.parse_args()
    main(top_n=args.top_n, horizon_td=args.horizon_td, rebalance_freq=args.rebalance_freq,
         lam=args.lam, c2=args.c2, shrink_factor=args.shrink_factor)
