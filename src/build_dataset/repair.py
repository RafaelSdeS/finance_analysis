"""repair.py — rescale adj_* price history where a split/inplit was left unadjusted."""

import json
import numpy as np
import pandas as pd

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


def repair_unadjusted_splits(prices):
    """Rescale adj_* history where the source left a split/inplit unadjusted.

    Most recorded events are already baked into adj_close. Where one isn't, the raw jump
    ln(1/factor) shows up as a fake daily return. Find it near the event date and divide all
    earlier adj_* prices by the factor. volume_adjusted is multiplied by it, so dollar volume
    holds. Raw `volume` moves only with raw OHLC: both show what was traded at the time.

    Events are recorded under the ticker of the time, so they are also matched against every
    later name in the continuity map.

    ponytail: events with |ln(1/factor)| < 0.3 can't be told apart from market moves.
    """
    if not CORPORATE_EVENTS_PATH.exists():
        print("corporate_events.parquet missing — skipping split repair")
        return prices

    ev = pd.read_parquet(CORPORATE_EVENTS_PATH)
    ev = ev[ev["factor"] > 0].copy()
    ev["date"] = pd.to_datetime(ev["date"])
    ev = ev[np.abs(np.log(1.0 / ev["factor"])) >= MIN_DETECTABLE_JUMP]

    events_map = json.loads(CONTINUITY_PATH.read_text()).get("events", [])
    # ticker -> every name in its chain: VVAR3 -> {VVAR3, VIIA3, BHIA3}
    descendants = {}
    for e in events_map:
        if e.get("type") not in ("tender", "keep_separate"):
            old, new = e.get("old"), e.get("new")
            if old and new:
                if old in descendants:
                    descendants[new] = descendants[old] | {new}
                    del descendants[old]
                else:
                    descendants[old] = {old}
                descendants[new] = descendants.get(new, {new}) | {new, old}
    new_rows = []
    for _, e in ev.iterrows():
        ticker = e.get("ticker")
        if ticker and ticker in descendants:
            for desc_ticker in descendants[ticker]:
                if desc_ticker != ticker:
                    e_copy = e.copy()
                    e_copy["ticker"] = desc_ticker
                    new_rows.append(e_copy)
    if new_rows:
        ev = pd.concat([ev, pd.DataFrame(new_rows)], ignore_index=True)

    print()
    print("=" * 80)
    print("REPAIRING UNADJUSTED SPLITS IN adj_* PRICES")
    print("=" * 80)

    # float while rescaling (pandas deprecates upcasting an int64 slice); back to int64 below
    for c in VOLUME_COLS:
        if c in prices.columns:
            prices[c] = prices[c].astype("float64")

    n_fixed = 0
    for ticker, g_ev in ev.groupby("ticker"):
        mask = prices["ticker"] == ticker
        if not mask.any():
            continue
        g_idx = prices.index[mask]  # trade_date-sorted (load_prices sorts)
        adj = prices.loc[g_idx, "adj_close"].to_numpy(dtype=float)
        dates = prices.loc[g_idx, "trade_date"].to_numpy()
        price_cols, vol_cols = (ADJ_PRICE_COLS + RAW_PRICE_COLS, VOLUME_COLS) \
            if ticker in RAW_OHLC_ALSO_UNADJUSTED else (ADJ_PRICE_COLS, ["volume_adjusted"])

        # The log's factor direction is inconsistent and one event can show up as several steps
        # days apart (TIMS3's /10000 is two /100 jumps). So match both directions, repair the
        # earliest jump first and rescan until clean.
        applied = set()
        for _ in range(2 * len(g_ev) + 2):  # bound: each pass fixes a new day
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.log(adj[1:] / adj[:-1])
            best = None  # (jump_row, factor)
            for _, e in g_ev.iterrows():
                lo = np.datetime64(e["date"] + pd.Timedelta(days=EVENT_WINDOW_DAYS[0]))
                hi = np.datetime64(e["date"] + pd.Timedelta(days=EVENT_WINDOW_DAYS[1]))
                win = (dates[1:] >= lo) & (dates[1:] <= hi)
                for factor in (e["factor"], 1.0 / e["factor"]):
                    expected = np.log(1.0 / factor)
                    cand = np.where(win & (np.abs(lr - expected) < JUMP_MATCH_TOL))[0]
                    for c in cand:
                        jump = c + 1  # first row already on the post-event scale
                        if dates[jump] in applied:
                            continue
                        if best is None or jump < best[0]:
                            best = (jump, factor)
                        break
            if best is None:
                break  # all windows clean — the normal case is zero passes
            jump, factor = best
            applied.add(dates[jump])
            prices.loc[g_idx[:jump], price_cols] /= factor
            vol_cols_present = [c for c in vol_cols if c in prices.columns]
            if vol_cols_present:
                prices.loc[g_idx[:jump], vol_cols_present] *= factor
            adj[:jump] /= factor
            n_fixed += 1
            print(f"  {ticker} {pd.Timestamp(dates[jump]).date()}: rescaled "
                  f"{jump} rows before factor-{factor:g} basis change")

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
    print()
    print("=" * 80)
    print("REPAIRING ISOLATED SINGLE-DAY adj_close GLITCHES")
    print("=" * 80)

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
