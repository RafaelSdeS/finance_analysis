"""
run_full_backtest.py -- the full pipeline (alpha -> covariance -> optimizer) through the backtest
harness, with a cost-sensitivity sweep, vs. equal-weight, BOVA11 and CDI. Scored over the same dates
as run_alpha_diagnostic.py, so the two compare.

Run: python -m src.portfolio.run_full_backtest [--top-n 50] [--horizon-td 252] [--rebalance-freq Q]
    [--lam 5.0] [--c2 2.0] [--shrink-factor 0.3] [--use-exposure]

--lam/--c2/--shrink-factor set a more conservative candidate (more risk aversion, a turnover
penalty, alpha shrunk toward 0), run after the sweep at the real 0.03% fee. Compare it with
the sweep's first row. The defaults are an order-of-magnitude guess, not tuned.
"""

import argparse

import pandas as pd

from src.portfolio import alpha, artifacts, contrarian
from src.portfolio.backtest import equal_weight_fn, run_backtest
from src.portfolio.metrics import (
    CRISIS_WINDOWS, active_return_report, excess_over_cdi_sharpe, full_report, information_ratio,
    print_regime_slices, print_report,
)
from src.portfolio.panel import load_panel, reference_curves
from src.portfolio.pipeline import make_full_weights_fn
from src.portfolio.run_alpha_diagnostic import scoring_start

ONE_WAY_COST_SWEEP = [0.0003, 0.0015, 0.003]  # 0.03% floor -> 0.15% -> 0.3%
_NO_REBALANCE_LOG = pd.DataFrame({"turnover": [0.0]})
W_MAX = 0.1


def _report_overlay_timing(exposure_by_date: dict, bova_curve: pd.Series) -> None:
    """Check the overlay's timing before trusting its numbers: exposure should rise near crisis
    troughs and fall near market highs."""
    exposure = pd.Series(exposure_by_date).sort_index()
    bova_dd = (bova_curve / bova_curve.cummax() - 1).reindex(exposure.index, method="ffill")
    print("\n=== Contrarian exposure vs BOVA11 drawdown, by regime ===")
    print(f"  overall mean exposure: {exposure.mean():.1%}  (band is 50-100%)")
    for name, (start, end) in CRISIS_WINDOWS.items():
        window = exposure[start:end]
        if len(window):
            print(f"  {name:<20} mean={window.mean():.1%}  min={window.min():.1%}  "
                  f"max={window.max():.1%}  n={len(window)}   <- want HIGH (buying the cannons)")
    near_ath = bova_dd >= -0.01
    if near_ath.any():
        print(f"  {'near BOVA11 all-time-highs':<20} mean={exposure[near_ath].mean():.1%}  "
              f"n={int(near_ath.sum())}   <- want LOW (selling at the violins)")


def main(top_n: int, horizon_td: int, rebalance_freq: str, lam: float, c2: float,
         shrink_factor: float, use_exposure: bool):
    panel = load_panel(top_n, horizon_td, rebalance_freq=rebalance_freq)
    # Measured from the calendar, so it is right for any rebalance_freq. The metrics default to 4
    # per year, which would under-annualize turnover for monthly runs.
    years_spanned = (panel.reb_dates.max() - panel.reb_dates.min()).days / 365.25
    rebalances_per_year = (len(panel.reb_dates) - 1) / years_spanned
    print(f"  measured {rebalances_per_year:.1f} rebalances/year from the membership calendar")

    print(f"Walk-forward alpha across {len(panel.reb_dates)} rebalance dates (shared by every "
          "configuration below: alpha doesn't depend on cost)...")
    preds = alpha.walk_forward_predict(panel.df, panel.reb_dates)
    start = scoring_start(preds, None)
    ic = alpha.rank_ic(preds, panel.df)
    exposure_by_date = contrarian.smoothed_exposure(panel.df, panel.reb_dates) if use_exposure else None

    price_wide = panel.prices.pivot(index="trade_date", columns="ticker", values="adj_close")  # NOT ffilled -- see pipeline.py
    cdi_daily = panel.cdi.set_index("trade_date")["cdi"]
    selic_daily = panel.df.drop_duplicates("trade_date").set_index("trade_date")["selic"].sort_index()

    def backtest(weights_fn, **kwargs):
        curve, log = run_backtest(panel.prices, panel.cdi, panel.membership, weights_fn, **kwargs)
        return curve[start:], log[log["date"] >= start]

    def report(name, curve, log=_NO_REBALANCE_LOG, **kwargs):
        print_report(name, full_report(curve, log, selic_daily=selic_daily, cdi_daily=cdi_daily,
                                        rebalances_per_year=rebalances_per_year, **kwargs))

    eq_curve, eq_log = backtest(equal_weight_fn)
    eq_returns = eq_curve.pct_change().dropna()
    bova_curve, cdi_only_curve = reference_curves(eq_curve.index, panel.cdi)
    report("Equal-weight baseline", eq_curve, eq_log)
    report("BOVA11 buy-and-hold", bova_curve)
    report("100% CDI", cdi_only_curve)
    if use_exposure:
        _report_overlay_timing(exposure_by_date, bova_curve)

    sweep = [(c1, 1.0, 0.0, 0.0) for c1 in ONE_WAY_COST_SWEEP]
    conservative = (ONE_WAY_COST_SWEEP[0], lam, c2, shrink_factor)
    for c1, lam_, c2_, shrink in [*sweep, conservative]:
        weights_fn = make_full_weights_fn(alpha.by_date(preds), price_wide, sigma_window=252,
                                           horizon_td=horizon_td, c1=c1, lam=lam_, c2=c2_, w_max=W_MAX,
                                           exposure_by_date=exposure_by_date, shrink_factor=shrink)
        curve, log = backtest(weights_fn, one_way_cost=c1)
        returns = curve.pct_change().dropna()
        artifacts.append_trial_log(
            {"strategy": "optimizer", "top_n": top_n, "horizon_td": horizon_td, "window": "full",
             "use_exposure": use_exposure, "rebalance_freq": rebalance_freq,
             "c1": c1, "lam": lam_, "c2": c2_, "shrink_factor": shrink},
            {"excess_cdi_sharpe": excess_over_cdi_sharpe(returns, cdi_daily),
             "info_ratio_vs_ew": information_ratio(returns, eq_returns),
             "rank_ic_mean": float(ic.mean())})
        report(f"Optimizer: one-way c1={c1:.4%}  lam={lam_}  c2={c2_}  shrink={shrink}", curve, log,
               benchmark_returns=eq_returns, n_trials=artifacts.count_trials())
        print("  Active return vs equal-weight, by regime:")
        print_regime_slices(active_return_report(returns, eq_returns, selic_daily))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--horizon-td", type=int, default=252)
    parser.add_argument("--rebalance-freq", default="Q",
                         help="pandas period alias, e.g. Q (quarterly) or M (monthly)")
    parser.add_argument("--lam", type=float, default=5.0, help="risk aversion of the conservative candidate")
    parser.add_argument("--c2", type=float, default=2.0, help="its quadratic turnover penalty")
    parser.add_argument("--shrink-factor", type=float, default=0.3,
                         help="its alpha shrinkage toward 0, in [0, 1]")
    parser.add_argument("--use-exposure", action="store_true",
                         help="cap equity by the contrarian overlay, as in run_alpha_diagnostic")
    main(**vars(parser.parse_args()))
