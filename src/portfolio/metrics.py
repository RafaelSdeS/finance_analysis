"""
metrics.py -- backtest evaluation: annualized return, Sharpe, deflated Sharpe, max drawdown,
turnover and holding period, and performance by regime.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS_PER_YEAR = 252

# Commonly referenced windows, as fixed calendar ranges.
CRISIS_WINDOWS = {
    "gfc_2008": ("2008-09-01", "2009-03-31"),
    "recession_2015_16": ("2015-01-01", "2016-12-31"),
    "covid_2020": ("2020-02-01", "2020-06-30"),
}


def annualized_return(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """returns: simple per-period returns (not log)."""
    n = len(returns)
    if n == 0:
        return float("nan")
    gross = (1 + returns).prod()
    return gross ** (periods_per_year / n) - 1


_DEGENERATE_STD = 1e-9  # below real daily noise (~1e-4), above float64 noise (~1e-16)


def sharpe_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    std = returns.std(ddof=1)
    if not std or np.isnan(std) or std < _DEGENERATE_STD:
        return float("nan")
    return (returns.mean() / std) * np.sqrt(periods_per_year)


def excess_over_cdi_sharpe(returns: pd.Series, cdi_daily: pd.Series,
                            periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Sharpe of (returns - CDI): "does this beat cash?". Plain sharpe_ratio() has no risk-free
    term, so 100% CDI itself scores ~42. `cdi_daily` is in %/trading day."""
    cdi_ret = cdi_daily.reindex(returns.index).ffill() / 100
    return sharpe_ratio((returns - cdi_ret).dropna(), periods_per_year)


def information_ratio(returns: pd.Series, benchmark_returns: pd.Series,
                       periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Sharpe of (returns - benchmark), e.g. vs equal-weight: what the model adds on top of the
    market exposure both share."""
    active = (returns - benchmark_returns.reindex(returns.index)).dropna()
    return sharpe_ratio(active, periods_per_year)


def newey_west_tstat(series: pd.Series, max_lag: int) -> float:
    """HAC (Newey-West, 1987) t-stat for "is the mean different from 0", for overlapping
    observations: consecutive quarterly rank-ICs share most of their label window, so the naive
    t-stat overstates significance. Bartlett kernel:
        Var(mean) = (1/n) * [gamma_0 + 2 * sum_{k=1}^{L} (1 - k/(L+1)) * gamma_k]
    `max_lag` (L) is the known overlap, i.e. label horizon / rebalance spacing.
    """
    x = series.dropna().to_numpy()
    n = len(x)
    if n < 2:
        return float("nan")
    x_dm = x - x.mean()
    gamma0 = (x_dm @ x_dm) / n
    var = gamma0
    for k in range(1, min(max_lag, n - 1) + 1):
        gamma_k = (x_dm[k:] @ x_dm[:-k]) / n
        weight = 1 - k / (max_lag + 1)
        var += 2 * weight * gamma_k
    se = np.sqrt(var / n)
    if not se or np.isnan(se) or se < _DEGENERATE_STD:
        return float("nan")
    return x.mean() / se


def max_drawdown(cum_values: pd.Series) -> float:
    """cum_values: a cumulative equity curve (levels, not returns)."""
    running_max = cum_values.cummax()
    return (cum_values / running_max - 1).min()


def deflated_sharpe_ratio(returns: pd.Series, n_trials: int = 1) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014): probability that the true Sharpe
    exceeds 0, corrected for skew and kurtosis and, if n_trials > 1, for having
    tried that many configurations. Above 0.95 is the usual bar."""
    n, std = len(returns), returns.std(ddof=1)
    if not std > _DEGENERATE_STD:  # CDI against itself; also catches NaN
        return float("nan")
    sr_hat = returns.mean() / std
    skew = returns.skew()
    kurt = returns.kurtosis() + 3  # pandas reports excess kurtosis

    base_term = 1 - skew * sr_hat + ((kurt - 1) / 4) * sr_hat ** 2

    if n_trials > 1:
        euler_mascheroni = 0.5772156649015329
        var_sr = base_term / (n - 1)
        sr0 = np.sqrt(var_sr) * (
            (1 - euler_mascheroni) * norm.ppf(1 - 1 / n_trials)
            + euler_mascheroni * norm.ppf(1 - 1 / (n_trials * np.e))
        )
    else:
        sr0 = 0.0

    denom = np.sqrt(base_term)
    if not denom or np.isnan(denom):
        return float("nan")
    z_score = (sr_hat - sr0) * np.sqrt(n - 1) / denom
    return norm.cdf(z_score)


def turnover_stats(rebalance_log: pd.DataFrame, rebalances_per_year: int = 4) -> dict:
    """`turnover` is sum(|Δw_i|) over equities per rebalance, so replacing the whole book reads
    as 2 (100% sold + 100% bought)."""
    turnover = rebalance_log["turnover"]
    annual_turnover = turnover.mean() * rebalances_per_year
    avg_holding_years = (2 / annual_turnover) if annual_turnover > 0 else float("inf")
    return {
        "annual_turnover": annual_turnover,
        "avg_holding_period_years": avg_holding_years,
        "no_trade_fraction": float((turnover < 1e-9).mean()),
    }


def _slice_summary(returns: pd.Series) -> dict:
    if len(returns) == 0:
        return {"n_days": 0, "annualized_return": float("nan"), "sharpe": float("nan")}
    return {
        "n_days": len(returns),
        "annualized_return": annualized_return(returns),
        "sharpe": sharpe_ratio(returns),
    }


def regime_slice(returns: pd.Series, selic_daily: pd.Series) -> dict:
    """Performance above and below the median SELIC of the period, and in the crisis windows."""
    aligned_selic = selic_daily.reindex(returns.index).ffill()
    median = aligned_selic.median()
    result = {
        "high_selic": _slice_summary(returns[aligned_selic > median]),
        "low_selic": _slice_summary(returns[aligned_selic <= median]),
    }
    for name, (start, end) in CRISIS_WINDOWS.items():
        window = returns[(returns.index >= start) & (returns.index <= end)]
        result[name] = _slice_summary(window)
    return result


def active_return_report(returns: pd.Series, benchmark_returns: pd.Series,
                          selic_daily: pd.Series) -> dict:
    """regime_slice() of (returns - benchmark): in which regimes the strategy beats it."""
    active = (returns - benchmark_returns.reindex(returns.index)).dropna()
    return regime_slice(active, selic_daily)


def full_report(equity_curve: pd.Series, rebalance_log: pd.DataFrame,
                 selic_daily: pd.Series = None, cdi_daily: pd.Series = None,
                 benchmark_returns: pd.Series = None, n_trials: int = 1,
                 rebalances_per_year: int = 4) -> dict:
    """Every metric for one equity curve. `rebalances_per_year` must match the log's cadence
    (4 quarterly, 12 monthly), or turnover and holding period are silently wrong.

    With `cdi_daily` the deflated Sharpe is of the excess over CDI. Deflating raw returns says
    nothing: with CDI near 10% a year almost anything beats zero."""
    returns = equity_curve.pct_change().dropna()
    to_deflate = returns if cdi_daily is None else (returns - cdi_daily.reindex(returns.index).ffill() / 100).dropna()
    report = {
        "annualized_return": annualized_return(returns),
        "sharpe": sharpe_ratio(returns),
        "n_trials": n_trials,
        "deflated_sharpe": deflated_sharpe_ratio(to_deflate, n_trials=n_trials),
        "max_drawdown": max_drawdown(equity_curve),
        **turnover_stats(rebalance_log, rebalances_per_year=rebalances_per_year),
    }
    if cdi_daily is not None:
        report["excess_cdi_sharpe"] = excess_over_cdi_sharpe(returns, cdi_daily)
    if benchmark_returns is not None:
        report["information_ratio"] = information_ratio(returns, benchmark_returns)
    if selic_daily is not None:
        report["regime_slices"] = regime_slice(returns, selic_daily)
    return report


def print_regime_slices(slices: dict) -> None:
    for slice_name, s in slices.items():
        print(f"    {slice_name:<20}n={s['n_days']:>5}   "
              f"ann.ret={s['annualized_return']:>8.2%}   sharpe={s['sharpe']:>8.3f}")


def print_report(name: str, report: dict) -> None:
    holding = report["avg_holding_period_years"]
    holding_str = "never trades" if np.isinf(holding) else f"{holding:.2f} years"
    print(f"\n=== {name} ===")
    print(f"  {'Annualized return':<22}{report['annualized_return']:>10.2%}")
    print(f"  {'Sharpe ratio':<22}{report['sharpe']:>10.3f}")
    if "excess_cdi_sharpe" in report:
        print(f"  {'Excess-CDI Sharpe':<22}{report['excess_cdi_sharpe']:>10.3f}")
    if "information_ratio" in report:
        print(f"  {'Info ratio vs EW':<22}{report['information_ratio']:>10.3f}")
    # one trial deflates nothing: that is the probabilistic Sharpe ratio
    label = "PSR" if report["n_trials"] == 1 else f"DSR@{report['n_trials']}"
    print(f"  {label + (' vs CDI' if 'excess_cdi_sharpe' in report else ''):<22}{report['deflated_sharpe']:>10.3f}")
    print(f"  {'Max drawdown':<22}{report['max_drawdown']:>10.2%}")
    print(f"  {'Annual turnover':<22}{report['annual_turnover']:>9.2f}x")
    print(f"  {'Avg holding period':<22}{holding_str:>10}")
    print(f"  {'No-trade fraction':<22}{report['no_trade_fraction']:>10.1%}")

    slices = report.get("regime_slices")
    if slices:
        print("  Regime breakdown:")
        print_regime_slices(slices)
