"""
labels.py -- forward excess return over CDI.

label_t = (adj_close_{t+H} / adj_close_t - 1) - (CDI compounded over the same H trading days).
The last H rows per ticker have no forward window and stay NaN. That NaN is the leakage boundary
and must never be filled. `cdi` is in %/trading day.

H counts the ticker's own rows, so pass its whole history: with rows missing, the window silently
stretches over the gap. A halted ticker's window does span more calendar time, which is why the
label comes with the date it became known, `label_close`, for the purge in alpha.py.

terminal_events (build_dataset.terminal_events.load_terminal_events()): a ticker that dies inside
the panel gets its realized payoff on those last rows, with CDI compounded only up to its last
date. That label is known once the ticker stopped and the registry recorded why, whichever is
later. Tickers without a resolved event keep the NaN.
"""

import numpy as np
import pandas as pd

HORIZON_12M_TD = 252


def forward_excess_return(df: pd.DataFrame, horizon_td: int = HORIZON_12M_TD,
                           terminal_events: pd.DataFrame | None = None) -> pd.DataFrame:
    """`label` and `label_close`, aligned to df.index. `df` needs ticker, trade_date, adj_close, cdi and
    adj_close_precision_degraded. terminal_events: see the module docstring."""
    working = df[["ticker", "trade_date", "adj_close", "cdi", "adj_close_precision_degraded"]]
    working = working.sort_values(["ticker", "trade_date"])
    g = working.groupby("ticker", sort=False)

    adj_close = working["adj_close"].where(working["adj_close"] > 0)
    fwd_close = g["adj_close"].shift(-horizon_td)
    fwd_close = fwd_close.where(fwd_close > 0)
    fwd_ret = fwd_close / adj_close - 1

    log_cdi = np.log1p(working["cdi"] / 100)
    cum_log_cdi = log_cdi.groupby(working["ticker"], sort=False).cumsum()
    fwd_cum_log_cdi = cum_log_cdi.groupby(working["ticker"], sort=False).shift(-horizon_td)
    fwd_cdi = np.exp(fwd_cum_log_cdi - cum_log_cdi) - 1

    label = (fwd_ret - fwd_cdi).where(working["adj_close_precision_degraded"] != 1)
    label_close = g["trade_date"].shift(-horizon_td)

    if terminal_events is not None and len(terminal_events):
        events = terminal_events.set_index("ticker")
        payoff = working["ticker"].map(events["terminal_payoff"])
        # Only the rows within horizon_td of the ticker's last one. A NaN in mid-history has
        # another cause and must not get the final payoff.
        pos_from_end = g["trade_date"].transform("size") - 1 - g.cumcount()
        is_tail = pos_from_end < horizon_td
        needs_fill = (label.isna() & payoff.notna() & is_tail
                      & (adj_close > 0) & (working["adj_close_precision_degraded"] != 1))

        term_fwd_ret = payoff / adj_close - 1
        last_cum_log_cdi = cum_log_cdi.groupby(working["ticker"], sort=False).transform("last")
        term_fwd_cdi = np.exp(last_cum_log_cdi - cum_log_cdi) - 1
        term_label = term_fwd_ret - term_fwd_cdi

        label = label.where(~needs_fill, term_label)
        last_trade, delisted = g["trade_date"].transform("max"), working["ticker"].map(events["delist_date"])
        label_close = label_close.where(~needs_fill, last_trade.where(~(delisted > last_trade), delisted))

    return pd.DataFrame({"label": label, "label_close": label_close.where(label.notna())}).reindex(df.index)
