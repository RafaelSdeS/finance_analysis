"""cvm/ratios.py — fundamentals per ticker from CVM statements and shares outstanding."""

import json
import logging

import numpy as np
import pandas as pd

from .. import config, ratios, storage, validate
from .crosswalk import CROSSWALK_PATH
from .shares import SHARES_PATH, collect_shares
from .statements import FLOW_COLS, collect_statements, load_statements

log = logging.getLogger("cvm")

_TTM_COLS = FLOW_COLS + ["depr_amort"]
_TAX_RATE = 0.34  # statutory IRPJ+CSLL, an approximation of each company's effective rate


def _ttm(q: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Single-quarter flows -> trailing twelve months, on a complete quarter-end grid, so a missing
    filing gives NaN instead of summing non-adjacent quarters. `q`: one cnpj, sorted by
    reference_date."""
    if q.empty:
        return q.assign(**{c: pd.Series(dtype=float) for c in cols})
    full_idx = pd.date_range(q["reference_date"].min(), q["reference_date"].max(), freq="QE")
    grid = q.set_index("reference_date")[cols].reindex(full_idx)
    ttm = grid.rolling(4, min_periods=4).sum()
    out = q.copy()
    for c in cols:
        out[c] = ttm[c].reindex(q["reference_date"]).to_numpy()
    return out


def ratios_from_statements(q: pd.DataFrame, corporate_name: str) -> pd.DataFrame:
    """One cnpj's quarterly statements, with close_price and shares_outstanding, -> the raw
    fundamentals schema. Flows are TTM for every ticker, so a column means the same thing on
    every row; balance-sheet items stay point-in-time. Output is in full R$ (CVM files in
    thousands)."""
    g = _ttm(q.sort_values("reference_date"), [c for c in _TTM_COLS if c in q.columns])

    # Single-quarter companions, which show a loss-to-profit turn that TTM smooths over.
    q_sorted = q.sort_values("reference_date")
    for c in ("net_revenue", "net_income"):
        g[f"{c}_q"] = q_sorted[c].to_numpy() if c in q_sorted.columns else float("nan")

    # Scale the raw inputs, before cash/debt/ebitda are derived from them. market_cap is already
    # in full units.
    for c in ("net_income", "equity", "net_revenue", "ebit", "total_assets",
              "current_assets", "current_liabilities", "gross_profit", "depr_amort",
              "cash_caixa", "cash_aplic", "debt_st", "debt_lt",
              "net_revenue_q", "net_income_q"):
        if c in g.columns:
            g[c] = g[c] * 1000.0

    def col(name):
        return g[name] if name in g.columns else pd.Series(float("nan"), index=g.index)

    g["cash"] = col("cash_caixa").fillna(0) + col("cash_aplic").fillna(0)
    g.loc[col("cash_caixa").isna() & col("cash_aplic").isna(), "cash"] = float("nan")
    g["total_debt"] = col("debt_st").fillna(0) + col("debt_lt").fillna(0)
    g.loc[col("debt_st").isna() & col("debt_lt").isna(), "total_debt"] = float("nan")
    # NaN for banks, whose statements have no EBIT
    g["ebitda"] = col("ebit") + col("depr_amort")

    g = g.assign(**ratios.compute_ratios(g, tax_rate=_TAX_RATE))
    # CVM files gross profit directly, with no cost_of_revenue line
    g["gross_margin"] = col("gross_profit") / col("net_revenue") * 100
    g["net_margin_q"] = col("net_income_q") / col("net_revenue_q") * 100
    g["roe_q"] = col("net_income_q") / col("equity") * 100
    g["corporate_name"] = corporate_name

    keep = ["reference_date", "close_price", "shares_outstanding", "market_cap",
            "pl", "pvp", "ev_ebitda", "ev_ebit", "p_ebitda", "p_ebit", "p_sr",
            "lpa", "vpa", "gross_margin", "net_margin", "ebitda_margin", "ebit_margin",
            "roe", "roa", "roic", "ebit_over_assets", "asset_turnover", "p_assets",
            "current_ratio", "debt_equity", "net_debt_equity", "net_debt_ebitda",
            "net_debt_ebit", "cagr_revenue_5y", "cagr_earnings_5y",
            "net_income", "equity", "net_revenue", "total_debt", "ebitda", "ebit",
            "net_debt", "cash", "total_assets", "current_assets", "current_liabilities",
            "net_revenue_q", "net_income_q", "net_margin_q", "roe_q",
            "corporate_name"]
    for c in keep:  # banks lack some accounts
        if c not in g.columns:
            g[c] = float("nan")
    g = g[keep]
    # division by zero gives inf; never store it
    num = g.select_dtypes(include="number").columns
    g[num] = g[num].replace([float("inf"), float("-inf")], float("nan"))
    return g


def _price_asof(prices: pd.DataFrame, ref_dates: pd.Series) -> pd.Series:
    """Last close at or before each reference date (NaN when none)."""
    px = prices[["trade_date", "close"]].sort_values("trade_date")
    merged = pd.merge_asof(
        pd.DataFrame({"reference_date": ref_dates}).sort_values("reference_date"),
        px, left_on="reference_date", right_on="trade_date", direction="backward")
    return merged.set_index("reference_date")["close"].reindex(ref_dates).to_numpy()


def _shares_asof(shares: pd.DataFrame, cnpj: str, ref_dates: pd.Series):
    """(shares, effective_date, previous filing's shares) in force at each ref_date. The last two
    let _apply_share_events tell which splits the filing already reflects."""
    tl = shares[shares["cnpj"] == cnpj].sort_values("effective_date")
    if tl.empty:
        nan_shares = pd.Series(float("nan"), index=ref_dates.index)
        nat_dates = pd.Series(pd.NaT, index=ref_dates.index)
        return nan_shares.to_numpy(), nat_dates.to_numpy(), nan_shares.to_numpy()
    tl = tl.assign(prev_shares=tl["shares"].shift(1))
    merged = pd.merge_asof(
        pd.DataFrame({"reference_date": ref_dates}).sort_values("reference_date"),
        tl[["effective_date", "shares", "prev_shares"]],
        left_on="reference_date", right_on="effective_date", direction="backward")
    merged = merged.set_index("reference_date").reindex(ref_dates)
    return (merged["shares"].to_numpy(), merged["effective_date"].to_numpy(),
            merged["prev_shares"].to_numpy())


# Some events are recorded twice within days, as "1000:1" and "1:0.001". Collapse them.
_EVENT_DEDUP_WINDOW_DAYS = 10
_EVENT_DEDUP_TOL = 0.02


def _ticker_family(ticker: str) -> set[str]:
    """Every code linked to `ticker` by renames/mergers, in both directions. A split is recorded
    under the code of the time: TIMP3's file needs the one recorded under TIMS3."""
    events = json.loads(config.CONTINUITY_PATH.read_text()).get("events", [])
    parent = {}

    def find(t):
        parent.setdefault(t, t)
        root = t
        while parent[root] != root:
            root = parent[root]
        while parent[t] != root:  # path compression
            parent[t], t = root, parent[t]
        return root

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for e in events:
        if e.get("type") in ("tender", "keep_separate"):
            continue  # no splice -- these stay genuinely independent histories
        old, new = e.get("old"), e.get("new")
        if old and new:
            union(old, new)

    if ticker not in parent:
        return {ticker}
    root = find(ticker)
    return {t for t in parent if find(t) == root}


def _share_events(ticker: str) -> pd.DataFrame:
    """Recorded splits for `ticker` and its family, one row per real event, as (date,
    share_multiplier). The multiplier is ratio_to/ratio_from: above 1 for a split, below 1 for a
    reverse split."""
    if not config.CORP_EVENTS_PATH.exists():
        return pd.DataFrame(columns=["date", "share_multiplier"])
    ev = pd.read_parquet(config.CORP_EVENTS_PATH)
    ev = ev[(ev["ticker"].isin(_ticker_family(ticker)))
            & (ev["ratio_from"] > 0) & (ev["ratio_to"] > 0)].copy()
    if ev.empty:
        return pd.DataFrame(columns=["date", "share_multiplier"])
    ev["date"] = pd.to_datetime(ev["date"])
    ev["share_multiplier"] = ev["ratio_to"] / ev["ratio_from"]
    ev = ev.sort_values("date")

    kept = []
    for _, row in ev.iterrows():
        if kept and (row["date"] - kept[-1]["date"]).days <= _EVENT_DEDUP_WINDOW_DAYS \
                and abs(row["share_multiplier"] - kept[-1]["share_multiplier"]) < _EVENT_DEDUP_TOL:
            continue  # same real event, already counted
        kept.append(row)
    return pd.DataFrame(kept)[["date", "share_multiplier"]].reset_index(drop=True)


def _apply_share_events(shares_vals, effective_dates, ref_dates: pd.Series, ticker: str,
                         prev_shares_vals=None):
    """Apply splits that happened after the matched share filing and up to ref_date, because
    companies don't always file an updated count (TIMS3 never did after its 2025 reverse split).

    `prev_shares_vals`: the previous filing's count. If the filing already jumped by an event's
    factor (RVEE3 did, the day before the recorded date), the event isn't applied again. None
    disables that check. A company with no share filing at all stays NaN.
    """
    events = _share_events(ticker)
    if events.empty:
        return shares_vals
    out = np.array(shares_vals, dtype=float)
    # list() drops whatever index came in, so .iloc[i] lines up with out[i]
    ref_dates = pd.to_datetime(pd.Series(list(ref_dates)))
    eff_dates = pd.Series(list(effective_dates))
    prev_shares = (pd.Series(float("nan"), index=range(len(out))) if prev_shares_vals is None
                   else pd.Series(list(prev_shares_vals)))
    for i in range(len(out)):
        if pd.isna(out[i]) or pd.isna(eff_dates.iloc[i]):
            continue
        applicable = events[(events["date"] > eff_dates.iloc[i]) & (events["date"] <= ref_dates.iloc[i])]
        if applicable.empty:
            continue
        prev = prev_shares.iloc[i]
        if pd.notna(prev) and prev != 0:
            observed_ratio = out[i] / prev
            applicable = applicable[
                ~np.isclose(applicable["share_multiplier"], observed_ratio, rtol=_EVENT_DEDUP_TOL)
            ]
        if not applicable.empty:
            out[i] *= applicable["share_multiplier"].prod()
    return out


def build_fundamentals(tickers: list[str] | None = None, rebuild: bool = False) -> None:
    """Write fundamentals for every crosswalk ticker that has a prices file. rebuild=False only
    fills in missing files; rebuild=True recomputes all, replacing every stored quarter."""
    xwalk = pd.read_parquet(CROSSWALK_PATH)
    stmts = load_statements()
    shares = pd.read_parquet(SHARES_PATH) if SHARES_PATH.exists() else pd.DataFrame(
        columns=["cnpj", "effective_date", "shares"])

    todo = xwalk if tickers is None else xwalk[xwalk["ticker"].isin(tickers)]
    written = skipped = 0
    for _, row in todo.iterrows():
        ticker, cnpj = row["ticker"], row["cnpj"]
        out = config.FUND_DIR / f"{ticker}.parquet"
        px_path = config.PRICES_DIR / f"{ticker}.parquet"
        if (out.exists() and not rebuild) or not px_path.exists():
            skipped += 1
            continue
        q = stmts[stmts["cnpj"] == cnpj].sort_values("reference_date")
        if q.empty:
            continue
        prices = pd.read_parquet(px_path)
        q = q.copy()
        q["close_price"] = _price_asof(prices, q["reference_date"])
        shares_vals, shares_eff_dates, shares_prev_vals = _shares_asof(shares, cnpj, q["reference_date"])
        q["shares_outstanding"] = _apply_share_events(
            shares_vals, shares_eff_dates, q["reference_date"], ticker, shares_prev_vals)

        df = ratios_from_statements(q, row["corporate_name"])
        df["ticker"] = ticker
        saved = storage._merge_save(df, out, "reference_date",
                                     validate.validate_fundamentals,
                                     f"cvm_fundamentals/{ticker}")
        if saved is not None:
            written += 1
            log.info("fundamentals %s: %d quarters (CVM)", ticker, len(saved))
    log.info("build_fundamentals: %d written, %d skipped (existing/no prices)", written, skipped)


def collect_fundamentals_cvm(tickers: list[str], mode: str) -> None:
    """The ("fundamentals", "cvm") entry of pipeline.py. Refreshes the current CVM year, then
    rebuilds. full_scale rebuilds the whole crosswalk and ignores `tickers`, which holds only
    active ones: delisted companies would otherwise never get fundamentals."""
    collect_statements()
    collect_shares()
    build_fundamentals(tickers=None if mode == "full_scale" else tickers, rebuild=True)
