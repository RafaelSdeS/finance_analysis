"""repair.py — rescale adj_* price history where a split/inplit was left unadjusted."""

import json
import numpy as np
import pandas as pd

from .console import banner
from .paths import CORPORATE_EVENTS_PATH, CONTINUITY_PATH

ADJ_PRICE_COLS = ["adj_open", "adj_high", "adj_low", "adj_close"]
RAW_PRICE_COLS = ["open", "high", "low", "close"]
VOLUME_COLS = ["volume", "volume_adjusted"]

# Raw OHLC is normally left alone, since it should show the nominal jump at a split. TIMS3's is
# itself unadjusted: TIMP3 (the same company before the rename) trades at exactly 100x it on
# every overlapping date, and only TIMP3's level fits CVM's share count.
RAW_OHLC_ALSO_UNADJUSTED = {"TIMS3"}

# An event is detectable only when its jump ln(1/factor) stands out from normal moves (0.3 is
# about ±35%), and the observed return must match within JUMP_MATCH_TOL. The window is wide
# because event dates are often recorded as the 1st of the month.
MIN_DETECTABLE_JUMP = 0.3
JUMP_MATCH_TOL = 0.15
EVENT_WINDOW_DAYS = (-10, 35)

# Don't add a guard that requires the new price level to persist. Every design tried rejected
# real recorded events, since illiquid tickers are too volatile, and no misfire has been found.


def _load_split_events():
    """Recorded splits and inplits that are big enough to detect. The log names a company by a later
    ticker, so each event is repeated for every former name in the continuity map."""
    ev = pd.read_parquet(CORPORATE_EVENTS_PATH)
    ev = ev[ev["factor"] > 0]
    ev = ev[np.abs(np.log(1.0 / ev["factor"])) >= MIN_DETECTABLE_JUMP].copy()

    former = {}  # BHIA3 -> {VVAR3, VIIA3}. In date order, or a chain would lose its first names.
    for e in sorted(json.loads(CONTINUITY_PATH.read_text())["events"], key=lambda e: e["date"]):
        if e["type"] not in ("tender", "keep_separate"):
            former.setdefault(e["new"], set()).update({e["old"]}, former.get(e["old"], ()))
    ev["ticker"] = [[t, *sorted(former.get(t, ()))] for t in ev["ticker"]]
    return ev.explode("ticker", ignore_index=True)


def _find_next_jump(dates, adj, events, applied):
    """(row, factor) of the earliest return that matches a recorded event, or None. `row` is the
    first one already on the new scale. The log's factor direction is inconsistent, so both match.
    `applied`: days already repaired."""
    with np.errstate(divide="ignore", invalid="ignore"):
        returns = np.log(adj[1:] / adj[:-1])
    days = dates[1:]
    fresh = ~np.isin(days, np.array(applied, dtype=days.dtype))
    first, last = (pd.Timedelta(days=d) for d in EVENT_WINDOW_DAYS)
    best = None
    for date, recorded in zip(events["date"], events["factor"]):
        window = fresh & (days >= np.datetime64(date + first)) & (days <= np.datetime64(date + last))
        for factor in (recorded, 1.0 / recorded):
            hits = np.flatnonzero(window & (np.abs(returns + np.log(factor)) < JUMP_MATCH_TOL))
            if len(hits) and (best is None or hits[0] + 1 < best[0]):
                best = (hits[0] + 1, factor)
    return best


def repair_unadjusted_splits(prices):
    """Rescale adj_* history where the source left a split/inplit unadjusted.

    Most recorded events are already baked into adj_close. Where one isn't, the raw jump
    ln(1/factor) shows up as a fake daily return. Find it near the event date and divide all
    earlier adj_* prices by the factor. volume_adjusted is multiplied by it, so dollar volume
    holds. Raw `volume` moves only with raw OHLC: both show what was traded at the time.

    ponytail: events with |ln(1/factor)| < 0.3 can't be told apart from market moves.
    """
    banner("REPAIRING UNADJUSTED SPLITS IN adj_* PRICES")

    # float while rescaling (pandas deprecates upcasting an int64 slice); back to int64 below
    for c in VOLUME_COLS:
        if c in prices.columns:
            prices[c] = prices[c].astype("float64")

    n_fixed = 0
    for ticker, events in _load_split_events().groupby("ticker"):
        rows = prices.index[prices["ticker"] == ticker]  # trade_date-sorted (load_prices sorts)
        if rows.empty:
            continue
        adj = prices.loc[rows, "adj_close"].to_numpy(dtype=float)
        dates = prices.loc[rows, "trade_date"].to_numpy()
        price_cols, vol_cols = (ADJ_PRICE_COLS + RAW_PRICE_COLS, VOLUME_COLS) \
            if ticker in RAW_OHLC_ALSO_UNADJUSTED else (ADJ_PRICE_COLS, ["volume_adjusted"])
        vol_cols = [c for c in vol_cols if c in prices.columns]

        # One event can show up as several steps days apart (TIMS3's /10000 is two /100 jumps), so
        # repair the earliest jump and rescan until clean. The normal case is none.
        applied = []
        while (jump := _find_next_jump(dates, adj, events, applied)) is not None:
            row, factor = jump
            applied.append(dates[row])
            prices.loc[rows[:row], price_cols] /= factor
            if vol_cols:
                prices.loc[rows[:row], vol_cols] *= factor
            adj[:row] /= factor
            n_fixed += 1
            print(f"  {ticker} {pd.Timestamp(dates[row]).date()}: rescaled "
                  f"{row} rows before factor-{factor:g} basis change")

    for c in VOLUME_COLS:
        if c in prices.columns:
            prices[c] = prices[c].round().astype("int64")

    print(f"Repaired {n_fixed} unadjusted events")
    return prices


def repair_isolated_adj_close_glitches(prices):
    """Fix a one-day adj_close value that disagrees with both neighbours while raw close is fine
    (a vendor batch defect hitting many tickers on the same dates).

    Uses ratio = adj_close/close: flat on ordinary days, changed for good by a real split, and
    changed then back again only by a glitch. `close` must also be flat across the window,
    otherwise it is the broken side and adj_close is right. The bad row gets the previous day's
    ratio.
    """
    banner("REPAIRING ISOLATED SINGLE-DAY adj_close GLITCHES")

    n_fixed = 0
    for ticker, g in prices.groupby("ticker"):
        if len(g) < 3:
            continue
        idx = g.index.to_numpy()
        close = g["close"].to_numpy(dtype=float)
        adj_close = g["adj_close"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(close > 0, adj_close / close, np.nan)
            lr_in = np.log(ratio[1:-1] / ratio[:-2])
            lr_revert = np.log(ratio[2:] / ratio[:-2])
            close_lr_in = np.log(close[1:-1] / close[:-2])
            close_lr_revert = np.log(close[2:] / close[:-2])
        glitch = (np.isfinite(lr_in) & np.isfinite(lr_revert)
                  & np.isfinite(close_lr_in) & np.isfinite(close_lr_revert)
                  & (np.abs(lr_in) >= MIN_DETECTABLE_JUMP) & (np.abs(lr_revert) < JUMP_MATCH_TOL)
                  & (np.abs(close_lr_in) < MIN_DETECTABLE_JUMP) & (np.abs(close_lr_revert) < MIN_DETECTABLE_JUMP))
        for r in np.where(glitch)[0] + 1:  # +1: back to the middle (glitch) row
            good_ratio = ratio[r - 1]
            for raw_col, adj_col in (("open", "adj_open"), ("high", "adj_high"),
                                      ("low", "adj_low"), ("close", "adj_close")):
                prices.loc[idx[r], adj_col] = g[raw_col].iloc[r] * good_ratio
            n_fixed += 1
            print(f"  {ticker} {pd.Timestamp(g['trade_date'].iloc[r]).date()}: "
                  f"repaired isolated adj_close glitch")

    print(f"Repaired {n_fixed} isolated adj_close glitches")
    return prices
