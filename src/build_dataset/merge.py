"""merge.py — join prices with fundamentals (no lookahead), company info,
macro series, and dividends into one daily panel."""

import numpy as np
import pandas as pd

from .features import rescale_price_linear_ratios
from .paths import CVM_CROSSWALK_PATH, MACRO_DIR
from .quality_filters import _statutory_available_date

# Tickers missing from company_info get their status from price recency: traded within this
# many days of the dataset's last date = ATIVO.
STATUS_INFERENCE_WINDOW_DAYS = 180

# SGS 433 stamps a month's IPCA on that month's first day, but IBGE publishes it around day
# 8-11 of the FOLLOWING month. One month plus this buffer always lands after the release.
IPCA_PUBLICATION_LAG_DAYS = 15

# selic_trend_20d's lookback, in trading days on the raw daily series.
SELIC_TREND_LOOKBACK_DAYS = 20

# Converts ipca's monthly rate to a daily equivalent.
TRADING_DAYS_PER_MONTH = 21

# How old a fundamental may be before price rows stop seeing it. Not a lookahead issue: it
# stops a company that no longer files but still trades from carrying years-old numbers. 550
# days sits just past the US 90th percentile and barely touches BR's quarterly cadence.
MAX_FUNDAMENTAL_STALENESS_DAYS = 550


# =============================================================================
# MERGE DAILY PRICES + QUARTERLY FUNDAMENTALS
# =============================================================================

def merge_prices_and_fundamentals(prices, fundamentals):
    """Attach to each price row the latest fundamentals already public on that date.

    One grouped merge_asof rather than a loop: collecting one frame per ticker and
    concatenating them runs out of memory at US scale."""

    print()
    print("=" * 80)
    print("MERGING PRICES + FUNDAMENTALS")
    print("=" * 80)

    # attach_filing_dates() normally sets this; the US build and some tests skip it.
    if "fundamentals_available_date" not in fundamentals.columns:
        fundamentals = fundamentals.assign(
            fundamentals_available_date=_statutory_available_date(fundamentals["reference_date"])
        )

    # merge_asof needs its key sorted across the whole frame, not within each ticker; `by`
    # still restricts matches to the same ticker.
    p = prices.sort_values("trade_date")
    # reference_date breaks ties: when a company files two quarters on the same day the later
    # quarter must win, and merge_asof keeps the row that sorts last.
    f = fundamentals.sort_values(["fundamentals_available_date", "reference_date"])

    # Backward + no exact matches: a filing received on day T is visible from T+1. CVM's dates
    # carry no time of day, and companies often file after the close.
    merged = pd.merge_asof(
        p,
        f,
        left_on="trade_date",
        right_on="fundamentals_available_date",
        by="ticker",
        direction="backward",
        allow_exact_matches=False,
        tolerance=pd.Timedelta(days=MAX_FUNDAMENTAL_STALENESS_DAYS),
    )

    # close_price arrives as the quarter-end price; replace it with the close on the filing
    # date, looked up in the same ticker's own history.
    has_filing = merged["fundamentals_available_date"].notna()
    if has_filing.any():
        filing_dates = merged.loc[has_filing, ["ticker", "fundamentals_available_date"]].sort_values(
            "fundamentals_available_date"
        )
        price_lookup = p[["ticker", "trade_date", "close"]].rename(
            columns={"trade_date": "fundamentals_available_date"}
        ).sort_values("fundamentals_available_date")
        price_at_filing = pd.merge_asof(
            filing_dates,
            price_lookup,
            on="fundamentals_available_date",
            by="ticker",
            direction="backward",
        )["close"]
        price_at_filing.index = filing_dates.index

        # The ratios were built on the old close_price, so rescale them by the same factor;
        # recompute_valuation_daily then covers filing date -> daily close. Without a
        # close_price column there is no old anchor to correct from.
        if "close_price" in merged.columns:
            old_close_price = merged["close_price"]
            factor = pd.Series(1.0, index=merged.index)
            factor.loc[has_filing] = (
                price_at_filing / old_close_price.loc[has_filing]
            ).where(old_close_price.loc[has_filing] > 0)
            merged = rescale_price_linear_ratios(merged, factor)

        merged.loc[has_filing, "close_price"] = price_at_filing

    # the global date sort above scrambled the row order
    merged = merged.sort_values(["ticker", "trade_date"], ignore_index=True)

    print(f"Merged rows: {len(merged)}")

    return merged


# =============================================================================
# ADD STATIC COMPANY INFO
# =============================================================================

def merge_company_info(df, company_info, dataset_end=None):
    """`dataset_end` is the WHOLE universe's last trade_date. The status rules below ask "did
    this ticker trade recently?", and a batch of names delisted in 2015 would take 2015 as now
    and mark them all ATIVO. Defaults to df's own max, correct only when df is everything."""

    print()
    print("=" * 80)
    print("ADDING COMPANY INFO")
    print("=" * 80)

    if dataset_end is None:
        dataset_end = df["trade_date"].max()

    # ticker_primary duplicates ticker — drop before merging
    company_info = company_info.drop(
        columns=[c for c in ["ticker_primary"] if c in company_info.columns]
    )

    merged = df.merge(
        company_info,
        on="ticker",
        how="left",
    )

    # Fill share classes missing from company_info from a sibling (ALPA3/ALPA4), matched by
    # base ticker because a missing row has no cvm_code to match on.
    missing_mask = merged["cvm_code"].isna()
    if missing_mask.any():
        base = company_info["ticker"].str.replace(r"\d+$", "", regex=True)
        info_by_base = (
            company_info.assign(_base=base)
            .dropna(subset=["cvm_code"])
            .drop_duplicates("_base")
            .set_index("_base")
        )
        # only the rows that need filling, and only base tickers present among them
        missing_base = merged.loc[missing_mask, "ticker"].str.replace(r"\d+$", "", regex=True)
        info_by_base = info_by_base[info_by_base.index.isin(missing_base.unique())]

        for b, info_row in info_by_base.iterrows():
            sel = missing_base.index[missing_base == b]
            if len(sel) == 0:
                continue
            # fillna raises on None values
            fill_values = {k: v for k, v in info_row.to_dict().items() if pd.notna(v)}
            merged.loc[sel] = merged.loc[sel].fillna(fill_values)

        still_missing = merged["cvm_code"].isna().sum()
        filled = missing_mask.sum() - still_missing
        print(f"Filled {filled} missing company_info rows from sibling tickers")
        if still_missing:
            print(f"  {still_missing} rows still missing (no cvm_code available)")

    # Then the CVM crosswalk, for cvm_code only.
    still_missing_code = merged["cvm_code"].isna()
    if still_missing_code.any() and CVM_CROSSWALK_PATH.exists():
        cvm_xwalk = pd.read_parquet(CVM_CROSSWALK_PATH)[["ticker", "cvm_code"]].drop_duplicates("ticker")
        cvm_map = dict(zip(cvm_xwalk["ticker"], cvm_xwalk["cvm_code"]))
        merge_tickers = merged.loc[still_missing_code, "ticker"].unique()
        xwalk_fill = sum(1 for t in merge_tickers if t in cvm_map)
        if xwalk_fill:
            merged.loc[still_missing_code, "cvm_code"] = (
                merged.loc[still_missing_code, "ticker"].map(cvm_map)
            )
            print(f"Filled {xwalk_fill} additional cvm_code values from CVM crosswalk")

    # No company_info at all: sector and cnpj can't be guessed, but status can be inferred from
    # price recency.
    status_missing = merged["status"].isna()
    if status_missing.any():
        last_trade = merged.groupby("ticker")["trade_date"].transform("max")
        is_recent = (dataset_end - last_trade).dt.days <= STATUS_INFERENCE_WINDOW_DAYS
        merged.loc[status_missing, "status"] = np.where(
            is_recent[status_missing], "ATIVO", "CANCELADA"
        )
        n_ativo = (status_missing & (merged["status"] == "ATIVO")).sum()
        n_cancelada = (status_missing & (merged["status"] == "CANCELADA")).sum()
        print(f"Inferred status from price recency ({STATUS_INFERENCE_WINDOW_DAYS}d window) "
              f"for {status_missing.sum()} rows: {n_ativo} ATIVO, {n_cancelada} CANCELADA "
              f"(sector/cnpj/etc. remain NaN — no data source to fill them from)")

    # A ticker that traded in the last 30 days is ATIVO even if company_info lags behind.
    very_recent_cutoff = dataset_end - pd.Timedelta(days=30)
    last_trade_per_ticker = merged.groupby("ticker")["trade_date"].transform("max")
    still_trading = last_trade_per_ticker >= very_recent_cutoff
    incorrectly_delisted = (merged["status"] == "CANCELADA") & still_trading
    if incorrectly_delisted.any():
        merged.loc[incorrectly_delisted, "status"] = "ATIVO"
        n_corrected = merged.loc[incorrectly_delisted, "ticker"].nunique()
        print(f"✓ Corrected {n_corrected} tickers marked CANCELADA but trading in last 30d to ATIVO")

    return merged


# =============================================================================
# ADD MACRO SERIES (SELIC, CDI, IPCA)
# =============================================================================

def merge_macro(dataset):

    print()
    print("=" * 80)
    print("ADDING MACRO SERIES")
    print("=" * 80)

    # Macro is ticker-independent, so join the small series first and merge once into the big
    # dataset. Outer join + ffill: chaining merge_asof would drop every publication date that
    # isn't on the first series' grid.
    macro = None
    for name in ("selic", "cdi", "ipca"):
        print(f"Merging {name}")
        m = pd.read_parquet(MACRO_DIR / f"{name}.parquet")[["reference_date", name]]
        if name == "selic":
            # On the raw daily series: per ticker-batch, a 20-row shift would cross tickers.
            m = m.sort_values("reference_date").copy()
            m["selic_trend_20d"] = m["selic"] - m["selic"].shift(SELIC_TREND_LOOKBACK_DAYS)
        if name == "ipca":
            m = m.copy()
            # Percent per trading day, on the same footing as selic/cdi (raw ipca is monthly).
            # Geometric, matching compute_macro_features' real_return.
            m["ipca_daily_equiv"] = (
                (1 + m["ipca"] / 100) ** (1 / TRADING_DAYS_PER_MONTH) - 1
            ) * 100
            # Move to a conservative availability date, or the merge leaks up to ~40 days of
            # future inflation.
            m["reference_date"] = (
                m["reference_date"] + pd.DateOffset(months=1) + pd.Timedelta(days=IPCA_PUBLICATION_LAG_DAYS)
            )
        macro = m if macro is None else macro.merge(m, on="reference_date", how="outer")

    macro = macro.sort_values("reference_date").ffill().rename(columns={"reference_date": "macro_date"})

    # Separate statements with `del`, so each full-frame copy is freed before the next one.
    dataset = dataset.sort_values("trade_date")
    merged = pd.merge_asof(
        dataset, macro, left_on="trade_date", right_on="macro_date", direction="backward",
    )
    del dataset
    del merged["macro_date"]  # in-place, unlike .drop(columns=...)

    return merged.sort_values(["ticker", "trade_date"], ignore_index=True)


# =============================================================================
# MERGE DIVIDENDS
# =============================================================================

def merge_dividends(dataset, dividends):

    print()
    print("=" * 80)
    print("MERGING DIVIDENDS")
    print("=" * 80)

    merged_dfs = []
    count = 0

    dividends_by_ticker = dict(tuple(dividends.groupby("ticker", sort=False)))

    for ticker, d in dataset.groupby("ticker", sort=False):

        if count % 50 == 0:
            print(f"Processing dividends for ticker #{count}")
        count += 1

        div = dividends_by_ticker.get(ticker, dividends.iloc[0:0]).sort_values("ex_date")

        if len(div) == 0:
            # has_dividends=0 means "never collected", as opposed to "paid nothing". The
            # yield/count columns are computed later by compute_dividend_features.
            d = d.copy()
            d["div_value_recent"] = 0.0
            d["has_dividends"] = 0
            merged_dfs.append(d)
            continue

        # latest dividend with ex_date <= trade_date
        merged = pd.merge_asof(
            d.sort_values("trade_date"),
            div[["ex_date", "value_per_share"]].rename(
                columns={"ex_date": "div_ex_date", "value_per_share": "div_value_recent"}
            ),
            left_on="trade_date",
            right_on="div_ex_date",
            direction="backward",
        ).drop(columns="div_ex_date")
        merged["has_dividends"] = 1

        merged_dfs.append(merged)

    result = pd.concat(merged_dfs, ignore_index=True)
    n_missing = result.loc[result["has_dividends"] == 0, "ticker"].nunique()
    print(f"Merged {len(dividends)} dividends into {len(result)} rows")
    print(f"  {n_missing} tickers have no dividend data collected (has_dividends=0)")

    return result


# =============================================================================
# PER-BATCH MERGING (memory bound)
# =============================================================================

class MergeBatcher:
    """batch_fn for compute_features_chunked: runs the 4 merges on one ticker-batch at a time.

    Forward-filling fundamentals onto the daily panel is where the frame gets wide, and the
    whole universe at once doesn't fit in memory. None of the merges is cross-sectional, so
    batching doesn't change results, with one exception: merge_company_info's status rules
    need the whole dataset's last date, so bind `dataset_end` via partial().

    `load_batch(tickers) -> (prices, fundamentals)`: US reads the batch from disk; BR slices
    frames already in memory, because its split repair and continuity steps need the universe.

    release() sets the held inputs to None once Pass 1 is done. Deleting the callee's reference
    wouldn't free them, since the caller still holds this object.
    """

    def __init__(self, load_batch, company_info, dividends,
                 company_info_fn=merge_company_info, macro_fn=merge_macro):
        self.load_batch = load_batch
        self.company_info = company_info
        self.dividends = dividends
        self.company_info_fn = company_info_fn
        self.macro_fn = macro_fn

    def __call__(self, batch_tickers):
        bt = set(batch_tickers)
        p, f = self.load_batch(bt)
        d = self.dividends[self.dividends["ticker"].isin(bt)]

        merged = merge_prices_and_fundamentals(p, f)
        del p, f  # superseded by `merged`
        merged = self.company_info_fn(merged, self.company_info)
        merged = self.macro_fn(merged)
        return merge_dividends(merged, d)

    def release(self):
        self.load_batch = self.company_info = self.dividends = None
        self.company_info_fn = self.macro_fn = None
