"""sec/companyfacts.py — SEC XBRL Company Facts -> tidy, as-first-reported fundamentals.

The 2007+ tier. The companyfacts API returns every tagged fact for a CIK with its `filed` date
and the fiscal period it describes. Point-in-time rule: take the earliest `filed` per
(concept, start, end), never key on period end. Apple's FY2008 net income was first filed at
$4.834B and restated to $6.119B a filing later.

Filers change tags over time (Apple's revenue moved through three), so CONCEPT_MAP holds an
ordered fallback list per line item, resolved PER PERIOD by _resolve_item.
"""

import json
import logging

import numpy as np
import pandas as pd

from . import http
from ..ratios import compute_ratios

log = logging.getLogger("sec")

COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

# XBRL didn't exist before this, so an older `end` is a placeholder left by filing software
# (always with value 0). Balance-sheet facts have no duration to filter on, so this is their
# only guard.
_MIN_PLAUSIBLE_END = pd.Timestamp("1995-01-01")

# Line item (compute_ratios' key) -> XBRL concepts in priority order. Entries marked ifrs-full
# serve foreign issuers filing 20-F; domestic filers never have them. Some foreign issuers have
# no tagged data at all and can't be recovered from this API.
CONCEPT_MAP = {
    "net_revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                    "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax",
                    "Revenue", "RevenueFromContractsWithCustomers"],  # ifrs-full
    # Banks, thrifts, mortgage REITs and BDCs (~9% of tickers) have none of these. They report
    # InterestIncomeExpenseNet + NoninterestIncome; that is a spread, not gross revenue, and
    # using it would corrupt every revenue ratio for the sector. Left NaN on purpose.
    "net_income": ["NetIncomeLoss", "ProfitLoss"],  # ProfitLoss doubles as the ifrs-full tag
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
               "Equity", "EquityAttributableToOwnersOfParent"],  # ifrs-full
    "total_assets": ["Assets"],  # identical literal tag name in both taxonomies
    "current_assets": ["AssetsCurrent", "CurrentAssets"],  # ifrs-full
    "current_liabilities": ["LiabilitiesCurrent", "CurrentLiabilities"],  # ifrs-full
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
             "CashAndCashEquivalents"],  # ifrs-full
    "ebit": ["OperatingIncomeLoss", "ProfitLossFromOperatingActivities"],  # ifrs-full; ~80% coverage
    "gross_profit_reported": ["GrossProfit"],         # ~80% coverage; gross_margin derived if absent
    "total_debt": ["LongTermDebt", "LongTermDebtNoncurrent", "DebtLongtermAndShorttermCombinedAmount",
                   "Borrowings"],  # ifrs-full; banks have no clean equivalent
    "shares_outstanding": ["CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding"],
    "cashflow_ops": ["NetCashProvidedByUsedInOperatingActivities",
                     "CashFlowsFromUsedInOperatingActivities"],  # ifrs-full
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
}

# Items whose `end` isn't a period end. EntityCommonStockSharesOutstanding is dated by the
# cover page, ~3 weeks after the quarter, so it is attached to the nearest period instead of
# creating one of its own.
_ATTACHED_ITEMS = {"shares_outstanding"}

# Concepts measured in "shares"; everything else in CONCEPT_MAP must be "USD".
_SHARES_UNIT_CONCEPTS = {"CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding"}


def fetch_companyfacts(cik: int) -> dict | None:
    resp = http.get(COMPANYFACTS_URL.format(cik=cik))
    if resp is None:
        return None
    return json.loads(resp.text)


def _facts_to_frame(facts: dict, concept: str) -> pd.DataFrame:
    """One concept's facts, from any taxonomy, as (start, end, val, filed, form, accn).

    Only the expected unit is accepted. Foreign issuers also tag facts in their own currency,
    and nothing downstream could tell yen from dollars, so a filer with no USD fact gets NaN.
    reject_sequential_outliers handles share counts with the right unit and wrong magnitude.
    """
    rows = []
    expected_unit = "shares" if concept in _SHARES_UNIT_CONCEPTS else "USD"
    for taxonomy in ("us-gaap", "ifrs-full", "dei"):
        units = facts.get("facts", {}).get(taxonomy, {}).get(concept, {}).get("units", {})
        for fact in units.get(expected_unit, []):
            rows.append({**fact, "_taxonomy": taxonomy})
    if not rows:
        return pd.DataFrame(columns=["start", "end", "val", "filed", "form", "accn", "_taxonomy"])
    df = pd.DataFrame(rows)
    keep = [c for c in ("start", "end", "val", "filed", "form", "accn", "_taxonomy") if c in df.columns]
    return df[keep]


def _quarterly_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only ~1-quarter (60-100 day) durations. XBRL tags the same `end` with quarterly,
    half-year, 9-month and annual figures, which would collide when merged on `end`.
    Balance-sheet facts have no `start` and pass through.

    ifrs-full rows are exempt: 20-F filers don't report quarterly, so all their durations are
    annual and the filter would drop everything.
    """
    if "start" not in df.columns or df.empty:
        return df
    dur = (pd.to_datetime(df["end"], errors="coerce") - pd.to_datetime(df["start"], errors="coerce")).dt.days
    is_ifrs = df["_taxonomy"] == "ifrs-full" if "_taxonomy" in df.columns else False
    return df[is_ifrs | dur.between(60, 100)]


def _annual_only(df: pd.DataFrame) -> pd.DataFrame:
    """Full fiscal-year (300-380 day) durations, used to derive a missing Q4 (see _derive_q4).
    ifrs-full rows are excluded: _quarterly_only already keeps them."""
    if "start" not in df.columns or df.empty:
        return df
    dur = (pd.to_datetime(df["end"], errors="coerce") - pd.to_datetime(df["start"], errors="coerce")).dt.days
    is_ifrs = df["_taxonomy"] == "ifrs-full" if "_taxonomy" in df.columns else False
    return df[~is_ifrs & dur.between(300, 380)]


def as_first_reported(facts: dict, concept: str, annual: bool = False) -> pd.DataFrame:
    """A concept's quarterly facts, keeping the EARLIEST filing per period, not the latest
    restatement. `annual=True` returns fiscal-year durations instead, only to derive Q4.

    Dates use errors="coerce": one filing has a `start` of "0202-02-01", and an uncaught error
    would discard the company's whole build over one bad fact.
    """
    df = _facts_to_frame(facts, concept)
    if df.empty:
        return df
    df = _annual_only(df) if annual else _quarterly_only(df)
    if df.empty:
        return df
    df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
    df["end"] = pd.to_datetime(df["end"], errors="coerce")
    df = df[df["end"] >= _MIN_PLAUSIBLE_END]
    if df.empty:
        return df
    key = ["start", "end"] if "start" in df.columns else ["end"]
    return (df.sort_values("filed")
              .drop_duplicates(subset=key, keep="first")
              .reset_index(drop=True))


def _derive_q4(quarterly: pd.DataFrame, annual: pd.DataFrame) -> pd.DataFrame:
    """Fill a missing standalone Q4 as FY total minus Q1+Q2+Q3. Most 10-Ks only tag the full
    year, which would leave every fiscal year-end NaN for flow items.

    Only where EXACTLY 3 quarters nest inside the fiscal year; otherwise it stays NaN. The
    derived row keeps the FY total's `filed` date, since Q4 isn't computable earlier. An
    existing Q4 is left alone.
    """
    if annual.empty or quarterly.empty:
        return quarterly
    if "start" not in quarterly.columns or "start" not in annual.columns:
        # facts without a `start`: both duration helpers return those unchanged
        return quarterly
    have_ends = set(quarterly["end"])
    rows = []
    for _, fy in annual.iterrows():
        if fy["end"] in have_ends:
            continue  # a real standalone Q4 fact already covers this FY end
        nested = quarterly[(quarterly["start"] >= fy["start"]) & (quarterly["end"] < fy["end"])]
        if len(nested) != 3:
            continue
        rows.append({"start": nested["end"].max(), "end": fy["end"],
                     "val": fy["val"] - nested["val"].sum(), "filed": fy["filed"],
                     "_derived": True})
    if not rows:
        return quarterly
    derived = pd.DataFrame(rows)
    return pd.concat([quarterly, derived], ignore_index=True).sort_values("end").reset_index(drop=True)


# Items where the fiscal year is the sum of its quarters. Balance-sheet items are snapshots,
# so a derived "Q4" would be meaningless for them.
_FLOW_ITEMS = {"net_revenue", "net_income", "ebit", "gross_profit_reported", "cashflow_ops", "capex"}

_FYE_TOLERANCE_DAYS = 20  # 52/53-week retail calendars can drift the FYE anchor by ~1-2 weeks


def ytd_to_discrete(df: pd.DataFrame, flow_cols: list[str] | None = None) -> pd.DataFrame:
    """Cumulative year-to-date flows (EX-27's 3/6/9/12-month exhibits, 10-Q cash flow) ->
    ~3-month figures, by differencing consecutive periods within a fiscal year. Shared by the
    ex27 and tenq tiers. Needs `period_months` and `end`, one row per period.

    Never guesses: when a period can't be rebuilt safely its flows become NaN and
    `flows_defined` is 0. Differences always use the RAW previous YTD row, so a missing link
    costs only the quarters that touch it.
    """
    if df.empty:
        return df
    if "period_months" not in df.columns:
        raise ValueError("ytd_to_discrete requires a period_months column")
    flow_cols = ([c for c in _FLOW_ITEMS if c in df.columns] if flow_cols is None
                 else [c for c in flow_cols if c in df.columns])

    df = df.sort_values("end").reset_index(drop=True)
    months = df["period_months"]
    end_dt = pd.to_datetime(df["end"])
    implied_start = pd.Series(
        [e - pd.DateOffset(months=int(m)) if pd.notna(m) else pd.NaT for e, m in zip(end_dt, months)],
        index=df.index)

    # A new fiscal year starts when the 3->6->9->12 cycle rolls over, or when the implied start
    # drifts from the group's anchor (the company changed its fiscal year end).
    group = np.zeros(len(df), dtype=int)
    gid, group_start = 0, implied_start.iloc[0]
    for i in range(1, len(df)):
        m, prev_m, s = months.iloc[i], months.iloc[i - 1], implied_start.iloc[i]
        reset = pd.isna(m) or pd.isna(prev_m) or m <= prev_m
        drift = pd.isna(s) or pd.isna(group_start) or abs((s - group_start).days) > _FYE_TOLERANCE_DAYS
        if reset or drift:
            gid += 1
            group_start = s
        group[i] = gid

    flows_defined = pd.Series(1, index=df.index, dtype="int8")
    flows_derived = pd.Series(0, index=df.index, dtype="int8")
    out_flows = df[flow_cols].copy()

    for _, idx in pd.Series(group, index=df.index).groupby(group).groups.items():
        idx = list(idx)
        first = idx[0]
        if months.loc[first] != 3:
            out_flows.loc[first, :] = np.nan
            flows_defined.loc[first] = 0
        prev_idx = first
        for cur in idx[1:]:
            step = months.loc[cur] - months.loc[prev_idx]
            ok = (not pd.isna(step)) and step == 3
            if ok:
                diff = df.loc[cur, flow_cols] - df.loc[prev_idx, flow_cols]
                # A negative difference in cumulative revenue means the two filings rest on
                # different restatement bases. net_income isn't checked: losses are real.
                if "net_revenue" in flow_cols and pd.notna(diff.get("net_revenue")) and diff["net_revenue"] < 0:
                    ok = False
            if ok:
                out_flows.loc[cur, :] = diff.values
                flows_derived.loc[cur] = 1
            else:
                out_flows.loc[cur, :] = np.nan
                flows_defined.loc[cur] = 0
            prev_idx = cur  # always the RAW row, never the just-computed discrete value

    result = df.drop(columns=flow_cols).copy()
    result[flow_cols] = out_flows
    result["flows_defined"] = flows_defined
    result["flows_derived"] = flows_derived
    result["period_months"] = pd.array([3] * len(result), dtype="Int8")
    return result.sort_values("end").reset_index(drop=True)


def _resolve_item(facts: dict, concepts: list[str], annual: bool = False) -> pd.DataFrame:
    """as_first_reported() across a line item's whole fallback list, choosing the best concept
    for each `end` independently: filers switch concepts mid-history, so one company-wide
    choice would lose years. On overlap the earlier concept in the list wins.
    """
    frames = []
    for priority, concept in enumerate(concepts):
        df = as_first_reported(facts, concept, annual=annual)
        if not df.empty:
            df = df.copy()
            df["_priority"] = priority
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    return (combined.sort_values(["end", "_priority"])
                     .drop_duplicates(subset="end", keep="first")
                     .drop(columns="_priority")
                     .reset_index(drop=True))


# Real splits rarely exceed 10-20x in one event; the scale errors in shares_outstanding are
# ~800x or larger.
_MAX_PLAUSIBLE_RATIO = 20.0


def reject_sequential_outliers(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """NaN out values of `col` outside the ticker's dominant order of magnitude, and flag them
    in f"{col}_rejected_outlier". Some filings report share counts 800x to 1,000,000x too
    large, which would corrupt market_cap and everything derived from it.

    Starts from the MAJORITY magnitude cluster (rounded log10) and walks outward both ways,
    comparing each value with the last ACCEPTED one. That handles an isolated bad quarter, a
    run of bad years, and a history that begins with bad values -- where starting from the
    first value would reject all the good ones.

    Not for flow or dollar items: those legitimately vary too much for a fixed ratio.

    Limits: a tie in cluster size goes to the earliest cluster, which may be wrong, and a
    ticker with a single value is kept as is.
    """
    df = df.reset_index(drop=True)
    vals = df[col]
    rejected = pd.Series(False, index=df.index)
    rejected[vals.notna() & (vals <= 0)] = True

    valid_idx = vals[vals.notna() & (vals > 0)].index
    if len(valid_idx) > 1:
        buckets = np.log10(vals[valid_idx]).round().astype(int)
        counts = buckets.value_counts()
        candidates = counts[counts == counts.max()].index
        # tie-break: the cluster that appears first in time (the index is chronological)
        majority_bucket = min(candidates, key=lambda b: (buckets == b).idxmax())
        majority_idx = list(buckets[buckets == majority_bucket].index)
        seed = majority_idx[0]
        seed_pos = list(valid_idx).index(seed)

        def _walk(order):
            last_good = vals[seed]
            for i in order:
                val = vals[i]
                ratio = val / last_good
                if ratio > _MAX_PLAUSIBLE_RATIO or ratio < 1 / _MAX_PLAUSIBLE_RATIO:
                    rejected.at[i] = True
                else:
                    last_good = val

        _walk(valid_idx[seed_pos + 1:])    # forward from the seed
        _walk(valid_idx[:seed_pos][::-1])  # backward from the seed

    df[f"{col}_rejected_outlier"] = rejected
    df.loc[rejected, col] = np.nan
    return df


_CLUSTER_TOL_DAYS = 10  # real quarters are ~90 days apart


def cluster_period_ends(dates) -> dict:
    """Map period-end dates within _CLUSTER_TOL_DAYS of each other to one representative date.
    Concepts for the same quarter can end a day apart (Coca-Cola: net income 2008-06-27, equity
    2008-06-28), and an exact merge would split the quarter into near-empty rows. Chaining is
    safe because real quarters are ~90 days apart.
    """
    uniq = sorted(set(dates))
    if not uniq:
        return {}
    clusters, current = [], [uniq[0]]
    for d in uniq[1:]:
        if (d - current[-1]).days <= _CLUSTER_TOL_DAYS:
            current.append(d)
        else:
            clusters.append(current)
            current = [d]
    clusters.append(current)
    return {d: c[len(c) // 2] for c in clusters for d in c}


_LEGAL_PERIOD_MONTHS = np.array([3, 6, 9, 12])


def _period_months(start: pd.Series, end: pd.Series) -> pd.Series:
    """Period length in months, snapped to 3/6/9/12. Plain rounding misclassifies the edges:
    52/53-week calendars vary by up to 10 days."""
    idx = start.index if hasattr(start, "index") else end.index
    months = (pd.to_datetime(end, errors="coerce") - pd.to_datetime(start, errors="coerce")).dt.days / 30.44
    result = pd.Series(pd.NA, index=idx, dtype="Int8")
    valid = months.notna()
    if valid.any():
        m = months[valid].to_numpy()
        snap = np.abs(m[:, None] - _LEGAL_PERIOD_MONTHS[None, :]).argmin(axis=1)
        result.loc[valid] = _LEGAL_PERIOD_MONTHS[snap]
    return result


def extract_line_items(facts: dict) -> pd.DataFrame:
    """One row per fiscal quarter with every CONCEPT_MAP item, each as first reported.

    Items keep their own `{item}_filed`. `fundamentals_available_date` is the MAX of those, so
    no value in the row is exposed before it was public.
    """
    resolved = {}
    for item, concepts in CONCEPT_MAP.items():
        df = _resolve_item(facts, concepts)
        if item in _FLOW_ITEMS and not df.empty:
            df = _derive_q4(df, _resolve_item(facts, concepts, annual=True))
        if df.empty:
            continue
        df = df.rename(columns={"val": item, "filed": f"{item}_filed"})
        keep = ["end", item, f"{item}_filed"]
        if item in _FLOW_ITEMS:
            # collapsed to one row-level period_months/flows_derived after the merge
            start = df["start"] if "start" in df.columns else pd.Series(pd.NaT, index=df.index)
            df[f"{item}_period_months"] = _period_months(start, df["end"])
            # `== True` so NaN counts as not derived, without a deprecated downcast
            df[f"{item}_derived"] = (df["_derived"] == True) if "_derived" in df.columns \
                else pd.Series(False, index=df.index)  # noqa: E712
            keep += [f"{item}_period_months", f"{item}_derived"]
        resolved[item] = df[keep]
    if not resolved:
        return pd.DataFrame()

    period_items = {k: v for k, v in resolved.items() if k not in _ATTACHED_ITEMS}
    attached_items = {k: v for k, v in resolved.items() if k in _ATTACHED_ITEMS}
    if not period_items:
        return pd.DataFrame()

    all_ends = pd.concat([df["end"] for df in period_items.values()])
    cluster_map = cluster_period_ends(all_ends)

    out = None
    for item, df in period_items.items():
        df = df.copy()
        df["end"] = df["end"].map(cluster_map)
        # an item's own periods are ~90 days apart, so duplicates here shouldn't happen
        df = df.drop_duplicates(subset="end", keep="first")
        out = df if out is None else out.merge(df, on="end", how="outer")
    out = out.sort_values("end").reset_index(drop=True)

    # Row-level period_months is the median, so one mistagged item can't swing the row.
    # flows_defined is always 1 here; only the ex27 and tenq tiers reject reconstructions.
    pm_cols = [c for c in out.columns if c.endswith("_period_months")]
    derived_cols = [c for c in out.columns if c.endswith("_derived")]
    out["period_months"] = (out[pm_cols].median(axis=1, skipna=True).round().astype("Int8")
                             if pm_cols else pd.Series(pd.NA, index=out.index, dtype="Int8"))
    out["flows_derived"] = (out[derived_cols].any(axis=1).astype("int8")
                             if derived_cols else pd.Series(0, index=out.index, dtype="int8"))
    out["flows_defined"] = pd.Series(1, index=out.index, dtype="int8")
    out = out.drop(columns=pm_cols + derived_cols)

    # Attached items join the nearest period. Outliers are rejected first, on the item's own
    # chronological sequence.
    for item, df in attached_items.items():
        df = df.sort_values("end")
        df = reject_sequential_outliers(df, item)
        out = pd.merge_asof(out.sort_values("end"), df, on="end",
                             direction="nearest", tolerance=pd.Timedelta(days=45))

    filed_cols = [c for c in out.columns if c.endswith("_filed")]
    out["fundamentals_available_date"] = out[filed_cols].max(axis=1)
    return out.sort_values("end").reset_index(drop=True)


def compute_us_ratios(line_items: pd.DataFrame, close_price_by_date: pd.Series | None = None) -> pd.DataFrame:
    """Row-wise compute_ratios(). `close_price_by_date`, indexed by `end`, enables the
    price-based ratios (pl/pvp/ev_*); without it they stay NaN."""
    rows = []
    for _, r in line_items.iterrows():
        raw = r.to_dict()
        if close_price_by_date is not None:
            raw["close_price"] = close_price_by_date.get(r["end"], np.nan)
        raw.setdefault("ebitda", np.nan)  # XBRL has no single EBITDA tag; not derived here
        ratios = compute_ratios(raw)
        rows.append({**raw, **ratios})
    return pd.DataFrame(rows)
