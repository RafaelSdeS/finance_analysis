"""
reanalyze.py -- deflated Sharpe of a saved run, without retraining, over the whole run and optionally
since a date.

Run: python -m src.portfolio.reanalyze [--run PATH] [--since 2016-01-01] [--n-trials N]
(default --run: the latest saved run)
"""

import argparse
from pathlib import Path

import pandas as pd

from src.portfolio import artifacts
from src.portfolio.metrics import deflated_sharpe_ratio


def dsr_stats(series: pd.Series, n_trials: int) -> dict | None:
    """Annualized mean, PSR (one trial) and DSR of a daily series; None if it is too short."""
    if len(series) < 2:
        return None
    return {
        "n": len(series),
        "ann_mean": series.mean() * 252,
        "psr_1": deflated_sharpe_ratio(series, n_trials=1),
        "dsr_n": deflated_sharpe_ratio(series, n_trials=n_trials),
    }


def main(run: str | None = None, since: str | None = None, n_trials: int | None = None):
    path = Path(run) if run else artifacts.latest_run()
    n_trials = n_trials or artifacts.count_trials()
    saved = artifacts.load_run(path)
    print(f"\nDeflated Sharpe of {path}\nconfig: {saved['config']}")

    alpha_returns = saved["alpha_curve"].pct_change().dropna()
    eq_returns = saved["eq_curve"].pct_change().dropna()
    cdi = saved["cdi_series"].reindex(alpha_returns.index).ffill() / 100

    # Never raw returns: with CDI near 10% a year, almost anything beats zero. PSR@1 asks "is the
    # edge real?"; DSR asks "does it survive having tried that many configurations?".
    for label, series in [("active-return-vs-EW", (alpha_returns - eq_returns).dropna()),
                          ("excess-CDI", (alpha_returns - cdi).dropna())]:
        print(f"\n=== {label} ===")
        for tag, start in [("full sample", None)] + ([(f"since {since}", since)] if since else []):
            stats = dsr_stats(series[start:], n_trials)
            if stats is None:
                print(f"  {tag}: too few observations")
                continue
            print(f"  {tag:<20} n={stats['n']:<5} ann.mean={stats['ann_mean']:>7.2%}  "
                  f"PSR@1={stats['psr_1']:.3f}  DSR@{n_trials}={stats['dsr_n']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="run directory (default: most recent)")
    parser.add_argument("--since", help="also score from this date on")
    parser.add_argument("--n-trials", type=int, help="default: counted from trials.csv")
    main(**vars(parser.parse_args()))
