"""sec/fds.py — EX-27 "Financial Data Schedule" parser (1995-2000 tier).

Structured tag-value financials the SEC required inside pre-XBRL filings until 2001. Share of
10-Ks carrying one, from a 224-filing sample:

    1994: 11%   1995: 82%   1996: 64%   1997: 79%
    1998: 68%   1999: 71%   2000: 75%   2001: 0%

So the usable window is 1995-2000; the edges are parsed too, but expect little there.

Only ARTICLE 5 (commercial/industrial, 83% of those filings) is mapped. Articles 6/7/9/UT
(funds, insurance, banks, utilities) use other tag vocabularies and are only flagged via
`fds_article`.

10-Qs of the period carry an EX-27 too, with cumulative YTD flows; build_cik_history turns
them into ~3-month figures via companyfacts.ytd_to_discrete.
"""

import logging
import re

import numpy as np
import pandas as pd

from . import companyfacts, cover_page, http
from ..ratios import compute_ratios

log = logging.getLogger("sec")

_EX27_BLOCK = re.compile(r"<TYPE>EX-27[^\n]*\n(.*?)(?=<TYPE>|</DOCUMENT>|\Z)", re.S)
_TAG_VALUE = re.compile(r"<([A-Z][A-Z0-9&-]*)>\s*([^\n<]*)")

# Article 5 (commercial/industrial) -> compute_ratios' raw-item schema.
ARTICLE_5_MAP = {
    "net_income": "NET-INCOME",
    "net_revenue": "TOTAL-REVENUES",
    "total_assets": "TOTAL-ASSETS",
    "current_assets": "CURRENT-ASSETS",
    "current_liabilities": "CURRENT-LIABILITIES",
    "cash": "CASH",
    "total_debt": "BONDS",
    "cost_of_revenue": "CGS",
}
# Absent from Article 5 and left NaN: shares_outstanding, ebitda, cash flow. Equity is the sum
# of two tags (COMMON + OTHER-SE), handled in extract_line_items.


def fetch_filing_text(filename: str) -> str | None:
    resp = http.get(f"https://www.sec.gov/Archives/{filename}")
    return resp.text if resp is not None else None


def parse_fds(text: str) -> list[dict]:
    """Raw tag-value dicts of ALL EX-27 exhibits in this filing. One filing can bundle several:
    Coca-Cola's 1998 10-K carries restated FY1995 and FY1996 before the FY1997 it reports."""
    return [{tag: val.strip() for tag, val in _TAG_VALUE.findall(m.group(1))}
            for m in _EX27_BLOCK.finditer(text)]


def _to_number(s: str) -> float:
    # "(2,424,212)" is a negative. Returning NaN instead would turn a negative OTHER-SE into 0
    # in extract_line_items' equity sum.
    s = (s or "").replace(",", "").strip()
    if not s or s.startswith("<"):
        return np.nan
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()")
    try:
        val = float(s)
    except ValueError:
        return np.nan
    return -val if neg else val


_QUARTERLY_PERIOD_TYPES = {"3-MOS": 3, "6-MOS": 6, "9-MOS": 9}


def extract_line_items(tags: dict) -> dict:
    """Article-5 raw line items, scaled by <MULTIPLIER>. Other articles return only
    {fds_article, fds_multiplier, ...}, so the caller can see why nothing else is there.

    Accepts <PERIOD-TYPE> YEAR (10-K) and 3-MOS/6-MOS/9-MOS (10-Q, cumulative YTD); any other
    value is skipped.
    """
    article = (tags.get("ARTICLE") or "").strip()
    # <MULTIPLIER> is optional. Walmart declares 1,000,000 in 1995/1996 and omits it in
    # 1997-2000 while still reporting in millions, so an absent tag is not "no scaling".
    # fds_multiplier_explicit lets build_cik_history tell the two apart.
    multiplier_explicit = "MULTIPLIER" in tags
    multiplier = _to_number(tags.get("MULTIPLIER", "1"))
    multiplier = 1.0 if np.isnan(multiplier) or multiplier == 0 else multiplier
    out = {"fds_article": article, "fds_multiplier": multiplier,
           "fds_multiplier_explicit": multiplier_explicit}
    period_type = (tags.get("PERIOD-TYPE") or "").strip().upper()
    if article != "5" or period_type not in ({"YEAR"} | _QUARTERLY_PERIOD_TYPES.keys()):
        return out
    out["period_months"] = 12 if period_type == "YEAR" else _QUARTERLY_PERIOD_TYPES[period_type]

    for item, tag in ARTICLE_5_MAP.items():
        out[item] = _to_number(tags.get(tag)) * multiplier
    common = _to_number(tags.get("COMMON"))
    other_se = _to_number(tags.get("OTHER-SE"))
    out["equity"] = (np.nan_to_num(common) + np.nan_to_num(other_se)) * multiplier \
        if not (np.isnan(common) and np.isnan(other_se)) else np.nan
    return out


def _parse_fds_date(s: str | None) -> pd.Timestamp:
    """EX-27 dates look like "DEC-31-1994"; NaT on anything malformed."""
    return pd.to_datetime(s, format="%b-%d-%Y", errors="coerce") if s else pd.NaT


def _fds_period_end(tags: dict) -> pd.Timestamp:
    """This exhibit's own period end. For a quarterly exhibit <FISCAL-YEAR-END> is the eventual
    full-year cutoff, which can be later than the filing itself, so <PERIOD-END> is mandatory
    there with no fallback: a missing one gives NaT and build_cik_history drops the row."""
    period_type = (tags.get("PERIOD-TYPE") or "").strip().upper()
    tag = "FISCAL-YEAR-END" if period_type == "YEAR" else "PERIOD-END"
    return _parse_fds_date(tags.get(tag))


def extract_and_compute(text: str) -> list[dict]:
    """One result per EX-27 exhibit in the filing: line items, compute_ratios() and
    `fds_period_end`. Ratios here are on raw, possibly cumulative-YTD values;
    build_cik_history recomputes them after ytd_to_discrete."""
    results = []
    for tags in parse_fds(text):
        items = extract_line_items(tags)
        period_end = _fds_period_end(tags)
        if items.get("fds_article") != "5":
            results.append({**items, "fds_period_end": period_end})
            continue
        results.append({**items, **compute_ratios(items), "fds_period_end": period_end})
    return results


EX27_ERA_END = "2002-12-31"  # one-year buffer past EX-27's 2001 elimination

# The fields <MULTIPLIER> scales
_DOLLAR_FIELDS = [*ARTICLE_5_MAP.keys(), "equity"]


def _rescale_dollar_fields_and_ratios(df: pd.DataFrame, idx, factor) -> None:
    """Rescale _DOLLAR_FIELDS by `factor` for rows `idx` and recompute their ratios, in place."""
    for col in _DOLLAR_FIELDS:
        if col in df.columns:
            df.loc[idx, col] = df.loc[idx, col] * factor
    corrected = df.loc[idx]
    ratios = corrected.apply(lambda r: compute_ratios(r.to_dict()), axis=1, result_type="expand")
    df.loc[idx, ratios.columns] = ratios


def _fill_missing_multipliers(df: pd.DataFrame) -> pd.DataFrame:
    """Borrow the multiplier from this CIK's own explicit exhibits for rows that omit the tag.

    A company usually keeps one scale across its filings (Walmart, Stanley Works), but not
    always: Gap and General Mills mix scaled and unscaled exhibits. So the borrowed factor is
    accepted only when it brings total_assets closer, in log scale, to the median of the CIK's
    explicit rows. Otherwise the row stays unscaled and unresolved, as it does when the CIK has
    no explicit exhibit at all.

    `fds_multiplier_resolved` marks every row settled here: explicit tag, already at the
    canonical scale, or rescaled. infer_multiplier_from_trusted_tiers relies on it, because
    `fds_multiplier == 1.0` alone can't tell "settled at 1.0" from "never touched".

    The canonical scale uses all explicit rows; only the plausibility reference needs
    total_assets.
    """
    df = df.copy()
    df["fds_multiplier_resolved"] = df["fds_multiplier_explicit"]
    if "total_assets" not in df.columns:
        return df  # nothing to judge plausibility against -- don't guess
    explicit = df[df["fds_multiplier_explicit"]]
    if explicit.empty:
        return df
    canonical = explicit["fds_multiplier"].mode().iloc[0]
    df["fds_multiplier_resolved"] |= (df["fds_multiplier"] == canonical)
    reference_rows = explicit[explicit["total_assets"].notna()]
    if reference_rows.empty:
        return df
    reference = reference_rows["total_assets"].abs().median()
    missing = ~df["fds_multiplier_explicit"] & (df["fds_multiplier"] != canonical)
    if not missing.any():
        return df
    sub = df.index[missing]
    factor = canonical / df.loc[sub, "fds_multiplier"]
    scaled_assets = (df.loc[sub, "total_assets"] * factor).abs()
    current_assets = df.loc[sub, "total_assets"].abs()
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled_dist = np.log10(scaled_assets / reference).abs()
        current_dist = np.log10(current_assets / reference).abs()
    accept = scaled_dist.index[scaled_dist < current_dist]  # NaN comparisons -> False, correctly excluded
    if len(accept) == 0:
        return df
    df.loc[accept, "fds_multiplier"] = canonical
    df.loc[accept, "fds_multiplier_resolved"] = True
    _rescale_dollar_fields_and_ratios(df, accept, factor.loc[accept])
    return df


# The multipliers EX-27 filers actually use. Trying only these avoids accepting a coincidental
# power of 10.
_VALID_MULTIPLIERS = (1.0, 1_000.0, 1_000_000.0)

# A reference above this is itself implausible for the small and mid caps that reach this
# path. Aura Systems' item6 reference reads $56 trillion; an ex27 candidate scaled by 1e6
# would "agree" with it only because both are wrong by the same magnitude.
_TRUSTED_REFERENCE_CEILING = 2e11  # $200B


def infer_multiplier_from_trusted_tiers(df: pd.DataFrame, trusted: pd.DataFrame,
                                         max_gap_days: int = 730) -> pd.DataFrame:
    """Second chance for rows _fill_missing_multipliers left unresolved: CIKs with no explicit
    <MULTIPLIER> in any exhibit (AEO, ATNI, FHI and others).

    `trusted` is the CIK's other tiers (item6/tenq/xbrl) combined. For each unresolved row,
    take the nearest trusted total_assets in time (within `max_gap_days`) and the valid
    multiplier that lands closest to it in log scale. It must land within 3x, so a stale or
    wrong reference can't force a match: the errors this fixes are 1000x or more.

    Never touches a row already marked `fds_multiplier_resolved`.
    """
    if "total_assets" not in df.columns or trusted.empty or "total_assets" not in trusted.columns:
        return df
    resolved = df["fds_multiplier_resolved"] if "fds_multiplier_resolved" in df.columns \
        else df["fds_multiplier_explicit"]
    unresolved = ~resolved & df["total_assets"].notna()
    if not unresolved.any():
        return df
    ref = trusted[["end", "total_assets"]].dropna()
    ref = ref[(ref["total_assets"] != 0) & (ref["total_assets"].abs() < _TRUSTED_REFERENCE_CEILING)]
    if ref.empty:
        return df
    ref = ref.sort_values("end")

    df = df.copy()
    left = (df.loc[unresolved, ["end", "total_assets"]]
              .rename(columns={"total_assets": "raw_assets"})
              .reset_index().rename(columns={"index": "row_id"})
              .sort_values("end"))
    matched = pd.merge_asof(left, ref, on="end", direction="nearest",
                             tolerance=pd.Timedelta(days=max_gap_days))
    matched = matched[matched["total_assets"].notna() & matched["raw_assets"].notna()
                       & (matched["raw_assets"] != 0)]

    accepted = []
    for row in matched.itertuples(index=False):
        raw, target = row.raw_assets, abs(row.total_assets)
        with np.errstate(divide="ignore", invalid="ignore"):
            best = min(_VALID_MULTIPLIERS, key=lambda f: abs(np.log10(abs(raw * f) / target)))
            best_dist = abs(np.log10(abs(raw * best) / target))
        if not (best_dist < np.log10(3)):
            continue
        df.at[row.row_id, "fds_multiplier"] = best
        accepted.append(row.row_id)

    if not accepted:
        return df
    df.loc[accepted, "fds_multiplier_resolved"] = True
    _rescale_dollar_fields_and_ratios(df, accepted, df.loc[accepted, "fds_multiplier"])
    return df


def build_cik_history(cik: int, filings: pd.DataFrame) -> pd.DataFrame:
    """Every Article-5 EX-27 exhibit for one CIK, from 10-Ks and 10-Qs up to EX27_ERA_END,
    including each comparative exhibit a filing bundles.

    `fundamentals_available_date` is the EDGAR filing date, not the period end. When several
    filings report the same period the EARLIEST wins (as first reported). 10-Q flows are
    cumulative YTD and are turned into ~3-month figures before returning.
    """
    cik_filings = filings[(filings["cik"] == cik)
                           & filings["form_type"].str.startswith(("10-K", "10-Q"))
                           & (filings["date_filed"] <= EX27_ERA_END)]
    rows = []
    for row in cik_filings.itertuples():
        text = fetch_filing_text(row.filename)
        if text is None:
            continue
        # One cover-page parse per filing, attached to every exhibit it bundles. For an older
        # comparative that is an approximation; the dedup below usually prefers that period's
        # own filing.
        shares_outstanding, shares_outstanding_asof = cover_page.extract_shares_outstanding(
            text, row.date_filed)
        for result in extract_and_compute(text):
            # total_assets is only present for Article 5 with an accepted PERIOD-TYPE
            if "total_assets" not in result:
                continue
            rows.append({**result, "cik": cik, "fundamentals_available_date": row.date_filed,
                         "fds_form": row.form_type, "fds_filename": row.filename,
                         "shares_outstanding": shares_outstanding,
                         "shares_outstanding_asof": shares_outstanding_asof})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = _fill_missing_multipliers(df)
    # A row without a period end can't be placed in time, and drop_duplicates treats
    # NaT == NaT, so keeping these would merge different periods into one bogus row.
    missing_period = df["fds_period_end"].isna()
    if missing_period.any():
        log.warning("fds CIK %s: dropping %d exhibit(s) with an unparseable "
                    "period end (<PERIOD-END>/<FISCAL-YEAR-END>)",
                    cik, missing_period.sum())
        df = df[~missing_period]
    if df.empty:
        return pd.DataFrame()
    # As first reported: the earliest filing to disclose a period wins. Must happen before
    # ytd_to_discrete, which needs one row per period.
    df = (df.sort_values("fundamentals_available_date")
            .drop_duplicates(subset="fds_period_end", keep="first")
            .sort_values("fds_period_end")
            .reset_index(drop=True))

    # 3/6/9-MOS flows are cumulative. Make them discrete, then recompute the ratios on those.
    df = df.rename(columns={"fds_period_end": "end"})
    df = companyfacts.ytd_to_discrete(df, flow_cols=["net_income", "net_revenue", "cost_of_revenue"])
    ratios = df.apply(lambda r: compute_ratios(r.to_dict()), axis=1, result_type="expand")
    df[ratios.columns] = ratios
    return df.rename(columns={"end": "fds_period_end"})


def measure_prevalence(filings: pd.DataFrame, years=range(1994, 2002), sample_per_year=28,
                        random_state=42) -> pd.DataFrame:
    """Share of 10-Ks carrying an EX-27, from a random sample per year. `filings` needs
    cik/form_type/date_filed/filename."""
    tenk = filings[filings["form_type"].str.startswith("10-K")]
    rows = []
    for year in years:
        grp = tenk[tenk["date_filed"].dt.year == year]
        if grp.empty:
            continue
        sample = grp.sample(min(sample_per_year, len(grp)), random_state=random_state)
        for row in sample.itertuples():
            text = fetch_filing_text(row.filename)
            exhibits = parse_fds(text) if text else []
            rows.append({"year": year, "has_ex27": bool(exhibits),
                         "article": exhibits[0].get("ARTICLE") if exhibits else None})
    return pd.DataFrame(rows)
