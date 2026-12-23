"""continuity.py — splice renamed/merged tickers into their surviving series."""

import json

import pandas as pd

from .paths import CONTINUITY_PATH

# The two legs are often adjusted for dividends from different anchors, so splicing at the
# exchange ratio alone leaves a fake jump in adj_close. Correct it with the factor observed at the
# boundary, unless the mismatch is within a normal day's move.
ADJ_RECONCILE_TOL = 0.10


def apply_ticker_continuity(prices, fundamentals, path=CONTINUITY_PATH):
    """Splice renamed/merged tickers into their surviving series.

    Event types (data_collection/br/ticker_continuity.json, maintained by hand):
      rename: same company under a new ticker. Splice prices AND fundamentals.
      merger: the old company ceased to exist. Splice prices by the exchange ratio and drop its
              fundamentals, so earlier rows have has_fundamentals=0.
      tender: cash-out, nothing to splice; terminal_events.py handles the payoff.

    Events apply in date order, so chains (VVAR3->VIIA3->BHIA3) resolve. The boundary is the new
    ticker's first trade, so approximate dates in the map are harmless.
    """
    events = sorted(json.loads(path.read_text())["events"], key=lambda e: e["date"])

    print()
    print("=" * 80)
    print("TICKER CONTINUITY (renames / mergers)")
    print("=" * 80)

    prices = prices.copy()
    fundamentals = fundamentals.copy()
    adj_cols = [c for c in ("adj_open", "adj_high", "adj_low", "adj_close") if c in prices.columns]
    price_cols = [c for c in ("open", "high", "low", "close") if c in prices.columns] + adj_cols

    # Boundaries come from the original input: a leg spliced by one event must not shift the next
    # one's boundary, which would bypass the duplicate guard below.
    first_trade = prices.groupby("ticker")["trade_date"].min()
    first_fund = fundamentals.groupby("ticker")["reference_date"].min()

    for ev in events:
        old, new, kind = ev["old"], ev["new"], ev["type"]
        ratio = float(ev.get("ratio", 1.0))
        if kind in ("tender", "keep_separate") or not (prices["ticker"] == old).any():
            continue

        # Optional: the old ticker can keep printing near-zero-volume rows after its last real
        # trade (see CCRO3->MOTV3's notes). Drop them instead of splicing them in.
        old_last_date = ev.get("old_last_date")
        if old_last_date is not None:
            stub = (prices["ticker"] == old) & (prices["trade_date"] > pd.Timestamp(old_last_date))
            if stub.any():
                print(f"    dropping {stub.sum()} dead-stub row(s) for {old} after {old_last_date}")
                prices = prices[~stub]

        boundary = first_trade.get(new)
        if boundary is not None:
            # no date overlap: past the boundary the new ticker is the record
            prices = prices[~((prices["ticker"] == old) & (prices["trade_date"] >= boundary))]
        old_rows = prices["ticker"] == old
        prices.loc[old_rows, price_cols] = prices.loc[old_rows, price_cols] * ratio
        # volume scales inversely, so dollar volume stays the same across the splice
        if kind == "merger" and ratio != 0:
            vol_cols_present = [c for c in ("volume", "volume_adjusted") if c in prices.columns]
            if vol_cols_present:
                # back to int, or the assignment turns the whole column into float
                scaled = (prices.loc[old_rows, vol_cols_present] / ratio).round()
                prices.loc[old_rows, vol_cols_present] = scaled.astype("int64")

        # reconcile the adj_close basis (see ADJ_RECONCILE_TOL)
        if boundary is not None and pd.notna(boundary) and adj_cols and old_rows.any():
            old_last = prices.loc[old_rows].sort_values("trade_date").iloc[-1]
            new_first_rows = prices.loc[(prices["ticker"] == new) & (prices["trade_date"] == boundary), "adj_close"]
            old_last_adj = old_last["adj_close"]
            if len(new_first_rows) and pd.notna(old_last_adj) and old_last_adj != 0 and pd.notna(new_first_rows.iloc[0]):
                adj_factor = new_first_rows.iloc[0] / old_last_adj
                # factors beyond 50x mean vendor corruption, not a real splice
                if abs(adj_factor - 1.0) > ADJ_RECONCILE_TOL:
                    if adj_factor > 50.0 or adj_factor < 0.02:
                        print(f"    WARNING: adj_close factor {adj_factor:.4f} outside [1/50, 50] — likely unrepaired split basis, skipping")
                    else:
                        prices.loc[old_rows, adj_cols] = prices.loc[old_rows, adj_cols] * adj_factor
                        print(f"    adj_close basis reconciled: {old}->{new} factor={adj_factor:.4f}")

        prices.loc[old_rows, "ticker"] = new

        f_old = fundamentals["ticker"] == old
        if kind == "rename":
            f_boundary = first_fund.get(new)
            if f_boundary is not None and pd.notna(f_boundary):
                fundamentals = fundamentals[~(f_old & (fundamentals["reference_date"] >= f_boundary))]
                f_old = fundamentals["ticker"] == old
            fundamentals.loc[f_old, "ticker"] = new
        else:  # merger: the acquired entity's books are not the survivor's
            fundamentals = fundamentals[~f_old]
        print(f"  {kind}: {old} -> {new}" + (f" (ratio {ratio})" if ratio != 1.0 else ""))

    dup = prices.duplicated(subset=["ticker", "trade_date"]).sum()
    if dup:
        raise ValueError(f"ticker continuity produced {dup} duplicate ticker+date "
                         f"price rows — two legs mapped to the same ticker? Check the map.")
    prices = prices.sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    fundamentals = fundamentals.sort_values(["ticker", "reference_date"]).reset_index(drop=True)
    return prices, fundamentals
