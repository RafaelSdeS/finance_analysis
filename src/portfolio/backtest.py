"""
backtest.py -- portfolio backtest harness. Weights drift with prices between rebalances instead
of being reset daily: that is what lets "winners run", the behavior a no-trade band exists for.

A held name that leaves the universe is sold at the next rebalance, with its cost counted.
"""

import numpy as np
import pandas as pd

from src.portfolio import universe as universe_mod

ONE_WAY_COST_DEFAULT = 0.0003  # 0.03%, B3's fee floor


def equal_weight_fn(date, universe: set, state: dict) -> dict:
    """Baseline: equal-weight the current universe at every rebalance."""
    n = len(universe)
    if n == 0:
        return {}
    w = 1.0 / n
    return {ticker: w for ticker in universe}


def make_alpha_weighted_fn(preds_by_date: dict, top_frac: float = 0.5, hold_frac: float | None = None,
                            exposure_by_date: dict | None = None):
    """Equal-weight the top `top_frac` by predicted alpha, keeping a held name while it stays in
    the looser `hold_frac` cut. That no-trade band avoids churn from ranking noise at the
    cutoff; None = no band. Equal-weights the universe on dates without a prediction.

    `exposure_by_date`: {date: equity cap} from contrarian.equity_exposure(). Scales the weights
    and leaves the rest in cash; None = always 100% equity."""
    hold_frac = top_frac if hold_frac is None else hold_frac
    def weights_fn(date, uni, state):
        preds = preds_by_date.get(date, {})
        # ticker breaks ties: trees often predict equal values, and `uni` is a set, whose order
        # changes in every process
        ranked = sorted((t for t in uni if t in preds), key=lambda t: (-preds[t], t))
        if not ranked:
            n = len(uni)
            return {t: 1.0 / n for t in uni} if n else {}
        n_buy = max(1, int(len(ranked) * top_frac))
        n_hold = max(n_buy, int(len(ranked) * hold_frac))
        buy_set = set(ranked[:n_buy])
        hold_set = set(ranked[:n_hold])
        currently_held = set(state.get("prev_weights", {}))
        chosen = buy_set | (currently_held & hold_set)
        exposure = exposure_by_date.get(date, 1.0) if exposure_by_date else 1.0
        w = exposure / len(chosen)
        return {t: w for t in chosen}
    return weights_fn


def _snap(date: pd.Timestamp, index: pd.DatetimeIndex) -> pd.Timestamp:
    """Snap `date` to itself if present, else the nearest earlier date in `index`."""
    if date in index:
        return date
    pos = index.get_indexer([date], method="ffill")[0]
    if pos == -1:
        raise ValueError(f"no date in index at or before {date}")
    return index[pos]


def run_backtest(prices: pd.DataFrame, cdi: pd.DataFrame, membership: pd.DataFrame,
                  weights_fn, one_way_cost: float = ONE_WAY_COST_DEFAULT) -> tuple:
    """
    prices: long DataFrame[ticker, trade_date, adj_close].
    cdi: DataFrame[trade_date, cdi], %/day.
    membership: point-in-time universe table (universe.liquid_universe()).
    weights_fn(date, universe, state) -> {ticker: weight}. Whatever is missing to 1 is cash.
        `state` has "prev_weights" (current weights, after drift).

    Returns (equity_curve indexed by trade_date, rebalance_log). The log's `turnover` is
    sum(|Δw_i|) over equities, so replacing the whole book reads as 2. Moving cash is free.
    """
    price_wide = prices.pivot(index="trade_date", columns="ticker", values="adj_close")
    price_wide = price_wide.ffill()  # forward-only, no lookahead
    all_dates = price_wide.index

    cdi_rate = cdi.set_index("trade_date")["cdi"].reindex(all_dates).ffill() / 100
    cum_log_cdi = np.log1p(cdi_rate).cumsum()

    reb_dates = universe_mod.rebalance_dates(membership)
    reb_dates = pd.DatetimeIndex([_snap(d, all_dates) for d in reb_dates if d <= all_dates[-1]])

    prev_shares: dict = {}
    prev_cash = 1.0
    log_rows = []
    curve = {}

    for k, t in enumerate(reb_dates):
        price_t = price_wide.loc[t]
        equity_value_t = sum(
            sh * price_t[tkr] for tkr, sh in prev_shares.items()
            if tkr in price_t.index and pd.notna(price_t[tkr])
        )
        port_value = prev_cash + equity_value_t
        prev_w = (
            {tkr: (sh * price_t[tkr]) / port_value for tkr, sh in prev_shares.items()
             if tkr in price_t.index and pd.notna(price_t[tkr])}
            if port_value > 0 else {}
        )

        current_universe = universe_mod.universe_at(membership, t)
        raw_new_w = weights_fn(t, current_universe, {"prev_weights": prev_w})
        # A name with no valid price at t is dropped and its capital stays in cash. Sorted, because
        # sums over a set's order differ in the last digit from one process to the next.
        new_w = {
            tkr: w for tkr, w in sorted(raw_new_w.items())
            if w and tkr in price_t.index and pd.notna(price_t[tkr]) and price_t[tkr] > 0
        }

        full_names = sorted(set(prev_w) | set(new_w))
        delta = {tkr: new_w.get(tkr, 0.0) - prev_w.get(tkr, 0.0) for tkr in full_names}
        turnover = sum(abs(v) for v in delta.values())
        cost = one_way_cost * turnover

        capital = port_value * (1 - cost)
        new_shares = {tkr: (capital * w) / price_t[tkr] for tkr, w in new_w.items()}
        cash_after = capital * (1 - sum(new_w.values()))

        log_rows.append({
            "date": t, "turnover": turnover, "cost": cost,
            "n_holdings": len(new_shares), "cash_weight": 1 - sum(new_w.values()),
            "port_value_pre_cost": port_value,
            "weights": dict(new_w),
        })

        next_t = reb_dates[k + 1] if k + 1 < len(reb_dates) else all_dates[-1]
        period_dates = all_dates[(all_dates >= t) & (all_dates <= next_t)]

        held_tickers = list(new_shares.keys())
        if held_tickers:
            equity_path = price_wide.loc[period_dates, held_tickers].mul(
                pd.Series(new_shares), axis=1
            ).sum(axis=1)
        else:
            equity_path = pd.Series(0.0, index=period_dates)

        cash_factor = np.exp(cum_log_cdi.loc[period_dates] - cum_log_cdi.loc[t])
        total_path = equity_path + cash_after * cash_factor
        curve.update(total_path.to_dict())
        # periods overlap by one day: the next one overwrites it, net of its rebalance cost

        prev_shares = new_shares
        prev_cash = cash_after * np.exp(cum_log_cdi.loc[next_t] - cum_log_cdi.loc[t])

    equity_curve = pd.Series(curve).sort_index()
    rebalance_log = pd.DataFrame(log_rows)
    return equity_curve, rebalance_log


def buy_and_hold_curve(prices: pd.Series, initial_value: float = 1.0) -> pd.Series:
    """Buy one asset (adj_close by trade_date) on its first date and hold it."""
    prices = prices.dropna()
    return initial_value * prices / prices.iloc[0]


def cdi_curve(cdi: pd.DataFrame, initial_value: float = 1.0) -> pd.Series:
    """100% CDI accrual curve. `cdi` needs trade_date/cdi (%/day)."""
    cdi_rate = cdi.set_index("trade_date")["cdi"].sort_index() / 100
    return initial_value * np.exp(np.log1p(cdi_rate).cumsum())
