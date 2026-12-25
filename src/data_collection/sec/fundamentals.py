"""sec/fundamentals.py — combine the SEC tiers into one point-in-time table per company:
XBRL (2007+), EX-27 (1995-2000), 10-Q HTML and Item 6 (both 2001-2006).

Item 6 is ANNUAL: its `fiscal_year` becomes `end` = Dec-31 of that year, corrected below for
other fiscal year ends, and rows are marked `fundamentals_tier == "item6"`.
"""

import logging
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from ..ratios import compute_ratios
from .. import config, validate
from ..storage import write_parquet
from . import companyfacts, crosswalk, fds, selected_financial_data, tenq, universe

log = logging.getLogger("sec")

# Which tier wins when two cover the same period, most reliable first: structured XBRL, then
# EX-27 tag values, then 10-Q tables (quarterly), then Item 6 (annual, most fragile parse).
_TIER_PRIORITY = {"xbrl": 0, "ex27": 1, "tenq": 2, "item6": 3}


def _derive_annual_q4(quarters: pd.DataFrame, annual: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Q4 = item6's annual total minus tenq's Q1+Q2+Q3. Returns (quarters + derived Q4s, the
    annual rows not consumed). Consumed rows are removed here: item6's `end` is approximate, so
    the later dedup could keep both the annual and the derived row for one period.

    A Q4 is derived only when all hold, otherwise the annual row is left alone:
      - exactly 3 quarters in (fy_end-370d, fy_end-20d], spaced 60-120 days apart, the last one
        60-120 days before the year end;
      - the derived revenue is 0-60% of the year. This is the one independent check, and it
        catches unit mismatches, wrong year matches and restatements.

    Non-flow columns keep item6's values, since they describe the same date.
    """
    if quarters.empty or annual.empty:
        return quarters, annual
    quarters = quarters.sort_values("end").reset_index(drop=True)
    flow_cols = [c for c in ("net_revenue", "net_income", "cost_of_revenue")
                 if c in annual.columns and c in quarters.columns]
    derived_rows, consumed_idx = [], []
    for idx, fy in annual.iterrows():
        fy_end = fy["end"]
        window = quarters[(quarters["end"] > fy_end - pd.Timedelta(days=370))
                           & (quarters["end"] <= fy_end - pd.Timedelta(days=20))].sort_values("end")
        if len(window) != 3:
            continue
        gaps = window["end"].diff().dt.days.dropna()
        if not gaps.between(60, 120).all():
            continue
        if not (60 <= (fy_end - window["end"].iloc[-1]).days <= 120):
            continue
        fy_revenue, q_revenue_sum = fy.get("net_revenue"), window["net_revenue"].sum()
        if pd.isna(fy_revenue) or pd.isna(q_revenue_sum):
            continue
        derived_revenue = fy_revenue - q_revenue_sum
        if not (0 <= derived_revenue <= 0.60 * fy_revenue):
            continue

        row = fy.to_dict()
        for c in flow_cols:
            fy_val, q_sum = row.get(c), window[c].sum()
            row[c] = (fy_val - q_sum) if pd.notna(fy_val) and pd.notna(q_sum) else float("nan")
        row["period_months"] = 3
        row["flows_derived"] = 1
        row["flows_defined"] = 1
        derived_rows.append(row)
        consumed_idx.append(idx)

    if not derived_rows:
        return quarters, annual
    derived = pd.DataFrame(derived_rows)
    ratios = derived.apply(lambda r: compute_ratios(r.to_dict()), axis=1, result_type="expand")
    derived[ratios.columns] = ratios
    quarters = (pd.concat([quarters, derived], ignore_index=True, sort=False)
                  .sort_values("end").reset_index(drop=True))
    annual = annual.drop(index=consumed_idx).reset_index(drop=True)
    return quarters, annual

# Spin-offs, split-offs and post-bankruptcy successors whose XBRL data includes comparatives
# from the PREDECESSOR, a legally different company. Rows with `end` before the date the new
# entity came into existence are dropped. Each was confirmed through its Form 10-12B/G or
# exchange offer. Redomiciliations, re-IPOs and mergers don't belong here (same company, or no
# predecessor still trading); rejected candidates are in docs/archive/US_EQUITIES_EXPANSION_PLAN.md.
PREDECESSOR_CUTOFFS = {
    1675149: "2016-06-29",  # AA: Alcoa Corp, spun from Alcoa Inc (now Arconic)
    2035989: "2024-09-06",  # AMRZ: Amrize, spun from Holcim
    1501585: "2010-10-15",  # HII: Huntington Ingalls, spun from Northrop Grumman
    1524472: "2011-07-11",  # XYL: Xylem, spun from ITT Corporation
    1560385: "2012-10-19",  # FWONA: Liberty Media tracking-stock spinoff vehicle
    2064953: "2025-05-01",  # SOLS: Solstice Advanced Materials, spun from Honeywell
    1856437: "2021-04-16",  # VSXY: Victoria's Secret & Co, spun from L Brands (Bath & Body Works)
    2011286: "2024-03-07",  # AMTM: Amentum, reverse-Morris-trust spin/merger with Jacobs Engineering
    1710366: "2017-07-11",  # CNR: Core Natural Resources, ex-CONSOL Mining spinoff lineage
    1795250: "2019-12-03",  # SPHR: Sphere Entertainment, spun from MSG Entertainment
    1727263: "2018-01-23",  # FTDR: Frontdoor, spun from ServiceMaster (now Terminix)
    1965040: "2023-02-13",  # FTRE: Fortrea, spun from Labcorp
    1751788: "2018-09-07",  # DOW: Dow Inc, DowDuPont 3-way split (siblings DD/CTVA)
    1996810: "2023-10-27",  # GEV: GE Vernova, spun from General Electric
    2058873: "2025-04-24",  # Q: Qnity Electronics, spun from DuPont
    2041385: "2024-12-17",  # RAL: Ralliant, spun from Fortive
    1670541: "2016-04-26",  # ADNT: Adient, spun from Johnson Controls
    1754301: "2018-10-09",  # FOXA: Fox Corp, split from 21st Century Fox (rest acquired by Disney)
    1571123: "2013-03-07",  # SAIC: "new" SAIC, spun from original SAIC (kept name Leidos)
    1519751: "2011-05-06",  # FBIN: Fortune Brands Innovations, spun from Fortune Brands Inc
    1624794: "2014-12-02",  # CSW: CSW Industrials, spun from Capital Southwest Corporation
    1627223: "2014-12-18",  # CC: Chemours, spun from DuPont
    1932393: "2022-07-29",  # GEHC: GE HealthCare, spun from General Electric
    1679049: "2016-07-15",  # INSW: International Seaways, spun from Overseas Shipholding Group
    1673358: "2016-05-03",  # YUMC: Yum China, spun from Yum! Brands
    1636519: "2015-03-27",  # MSGS: Madison Square Garden Sports, spun from MSG Entertainment
    1868275: "2021-07-26",  # CEG: Constellation Energy, spun from Exelon
    1564708: "2012-12-21",  # NWSA: "new" News Corp, split from original News Corporation (-> 21CF/Disney)
    1740332: "2018-06-14",  # REZI: Resideo, spun from Honeywell
    1929561: "2022-06-01",  # RXO: RXO Inc, spun from XPO Logistics
    1735707: "2018-05-01",  # GTX: Garrett Motion, spun from Honeywell
    1603923: "2014-04-02",  # WFRD: Weatherford International, 2019 Ch.11 successor entity
    1935979: "2022-07-01",  # BHVN: "new" Biohaven, remainder after main business sold to Pfizer
    1921963: "2022-04-21",  # ATMU: Atmus Filtration, carved out of Cummins
    2074176: "2025-06-30",  # VNOM: Viper Energy, Diamondback Energy mineral-rights tracking entity
    1889539: "2021-12-21",  # CRBG: Corebridge Financial, carved out of AIG
    1803696: "2020-02-18",  # ADEA: Adeia, spun from Xperi (rest continues as "new" Xperi)
    1944048: "2022-08-30",  # KVUE: Kenvue, spun from Johnson & Johnson
    1637459: "2015-03-25",  # KHC: Kraft Heinz -- predates Kraft Foods Group's OWN 2012 spinoff from Mondelez
    1895262: "2021-12-20",  # NE: Noble Corp, 2021 Chapter 11 successor (old Noble legally dissolved)
}


_FLOORS = {"total_assets": 1e5, "net_revenue": 1e4, "equity": 1e4}


def _reject_implausible_floors(df: pd.DataFrame, cik: int) -> pd.DataFrame:
    """NaN values below any real public filer's size, such as total_assets of 20: the unit
    caption was misread for that filing. Never guessed.

    reject_sequential_outliers would be wrong here: a company can legitimately grow 100x.

    Runs on each tier before they are combined, because infer_multiplier_from_trusted_tiers
    uses them as a reference and a bad value could confirm a wrong multiplier. Runs again at
    the end, because deriving Q4 can create new implausible values.

    ponytail: floors, not a parser fix. Some item6 rows get their year from a filing over 10
    years later; that would need its own investigation.
    """
    for col, floor in _FLOORS.items():
        if col not in df.columns:
            continue
        bad_scale = df[col].abs().between(0, floor, inclusive="left") & df[col].notna()
        if bad_scale.any():
            log.warning("fundamentals CIK %s: rejecting %d implausible %s value(s) "
                        "(< %.0f, below any real public filer's floor) -- now NaN",
                        cik, bad_scale.sum(), col, floor)
            df.loc[bad_scale, col] = float("nan")
    return df


def build_company_fundamentals(cik: int, filings: pd.DataFrame) -> pd.DataFrame:
    """One CIK's fundamentals across all tiers, one row per fiscal period, with
    `fundamentals_tier` and the real `fundamentals_available_date` (never the period end)."""
    frames = []

    xbrl = pd.DataFrame()
    facts = companyfacts.fetch_companyfacts(cik)
    if facts is not None:
        line_items = companyfacts.extract_line_items(facts)
        if not line_items.empty:
            xbrl = companyfacts.compute_us_ratios(line_items)
            xbrl["fundamentals_tier"] = "xbrl"
            xbrl = _reject_implausible_floors(xbrl, cik)
            frames.append(xbrl)

    ex27 = fds.build_cik_history(cik, filings)
    if not ex27.empty:
        ex27 = ex27.rename(columns={"fds_period_end": "end"})
        ex27["fundamentals_tier"] = "ex27"
        # appended to frames later: its multiplier check needs the other tiers first

    quarters = tenq.build_cik_history(cik, filings)
    if not quarters.empty:
        quarters["fundamentals_tier"] = "tenq"
        quarters = _reject_implausible_floors(quarters, cik)

    gap = selected_financial_data.build_cik_history(cik, filings)
    if not gap.empty:
        gap["end"] = pd.to_datetime(gap["fiscal_year"].astype(str) + "-12-31")
        # Dec-31 is wrong for other fiscal year ends, and shows up as a period ending after its
        # own filing (ADP's fiscal year ends in June).
        impossible = gap["end"] > gap["fundamentals_available_date"]
        if impossible.any():
            # Take the last calendar quarter-end before the offending filing as the company's
            # real year end, and apply its month, day and YEAR OFFSET to every row: "fiscal
            # 2005" can end in January 2005, so the safe quarter-end falls in 2004.
            flagged = gap.loc[impossible].iloc[0]
            q_end = flagged["fundamentals_available_date"] - pd.offsets.QuarterEnd(n=1, startingMonth=3)
            year_offset = q_end.year - flagged["fiscal_year"]
            gap["end"] = pd.to_datetime((gap["fiscal_year"] + year_offset).astype(str)
                                         + f"-{q_end.month:02d}-{q_end.day:02d}")
            # A row filed sooner than usual can still violate it; clamp that row on its own.
            still_bad = gap["end"] > gap["fundamentals_available_date"]
            if still_bad.any():
                gap.loc[still_bad, "end"] = (gap.loc[still_bad, "fundamentals_available_date"]
                                              - pd.offsets.QuarterEnd(n=1, startingMonth=3))
        gap["fundamentals_tier"] = "item6"
        gap = _reject_implausible_floors(gap, cik)

    # ex27 rows whose CIK never declares <MULTIPLIER> are checked against the other tiers.
    if not ex27.empty:
        others = [f for f in (xbrl, quarters, gap) if not f.empty]
        # concat([]) raises, and ex27 can be a company's only tier
        trusted = pd.concat(others, ignore_index=True, sort=False) if others else pd.DataFrame()
        ex27 = fds.infer_multiplier_from_trusted_tiers(ex27, trusted)
        frames.append(ex27)

    # Derived Q4 rows keep the item6 row's tier, so the tags must be set before this.
    if not quarters.empty and not gap.empty:
        quarters, gap = _derive_annual_q4(quarters, gap)
    if not quarters.empty:
        frames.append(quarters)
    if not gap.empty:
        frames.append(gap)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined["cik"] = cik
    combined["_priority"] = combined["fundamentals_tier"].map(_TIER_PRIORITY)
    # Tiers can date the same period a few days apart (item6's Dec-31 vs. the real "2007-09-29"),
    # so dedup by cluster rather than exact date. The winner keeps its own `end`.
    combined["_end_cluster"] = combined["end"].map(companyfacts.cluster_period_ends(combined["end"]))
    result = (combined.sort_values(["_end_cluster", "_priority"])
                       .drop_duplicates(subset="_end_cluster", keep="first")
                       .drop(columns=["_priority", "_end_cluster"])
                       .sort_values("fundamentals_available_date")
                       .reset_index(drop=True))

    # Enforce the invariant where all tiers meet. Some source facts are simply wrong: Walmart
    # has one for 2012-12-31 filed in March 2012.
    bad = result["end"] > result["fundamentals_available_date"]
    if bad.any():
        log.warning("fundamentals CIK %s: dropping %d row(s) with end > fundamentals_available_date "
                    "(source data anomaly) -- %s", cik, bad.sum(),
                    result.loc[bad, "end"].dt.date.tolist())
        result = result[~bad].reset_index(drop=True)

    cutoff = PREDECESSOR_CUTOFFS.get(cik)
    if cutoff:
        predecessor = result["end"] < pd.Timestamp(cutoff)
        if predecessor.any():
            log.warning("fundamentals CIK %s: dropping %d predecessor-entity row(s) before %s -- %s",
                        cik, predecessor.sum(), cutoff, result.loc[predecessor, "end"].dt.date.tolist())
            result = result[~predecessor].reset_index(drop=True)

    result = _reject_implausible_floors(result, cik)

    # Share counts come from up to 4 sources, so judge each against the full history.
    if "shares_outstanding" in result.columns:
        result = result.sort_values("end").reset_index(drop=True)
        result = companyfacts.reject_sequential_outliers(result, "shares_outstanding")
        result = result.sort_values("fundamentals_available_date").reset_index(drop=True)

    return result


def collect_fundamentals_us(tickers: list[str], fund_dir=None, workers: int = 8,
                             skip_existing: bool = False) -> None:
    """Build and save fundamentals for each ticker. Skips, and logs, tickers with no CIK in the
    tier-1 crosswalk or with no data in any tier.

    `workers` overlaps network latency; it doesn't raise the request rate, since
    http._throttle() is one lock shared by all threads.

    `skip_existing` is only for resuming a crashed run. After a parser fix leave it off, or the
    fix never reaches files already on disk.
    """
    fund_dir = fund_dir or config.US_FUNDAMENTALS_DIR
    fund_dir.mkdir(parents=True, exist_ok=True)
    cw = pd.read_parquet(crosswalk.CROSSWALK_PATH) if crosswalk.CROSSWALK_PATH.exists() \
        else crosswalk.build_crosswalk_tier1()
    ticker_to_cik = dict(zip(cw["ticker"], cw["cik"]))
    filings = pd.read_parquet(universe.FILINGS_PATH)

    def _one(ticker: str) -> None:
        if skip_existing and (fund_dir / f"{ticker}.parquet").exists():
            return
        cik = ticker_to_cik.get(ticker)
        if cik is None:
            log.info("fundamentals %s: no CIK in tier-1 crosswalk, skipping", ticker)
            return
        try:
            df = build_company_fundamentals(int(cik), filings)
        except Exception as e:
            log.error("fundamentals %s (CIK %s): skipping after error: %s", ticker, cik, e)
            return
        if df.empty:
            log.info("fundamentals %s (CIK %s): no data from either tier", ticker, cik)
            return
        vr = validate.validate_us_fundamentals(df)
        for w in vr.warnings:
            log.warning("fundamentals %s (CIK %s): %s", ticker, cik, w)
        write_parquet(df, fund_dir / f"{ticker}.parquet")
        log.info("fundamentals %s: %d rows (%s)", ticker, len(df),
                  df["fundamentals_tier"].value_counts().to_dict())

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_one, tickers))


if __name__ == "__main__":
    logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(message)s")
    all_priced = sorted(p.stem for p in config.US_PRICES_DIR.glob("*.parquet"))
    collect_fundamentals_us(all_priced)
