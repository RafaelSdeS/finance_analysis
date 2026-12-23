"""sec/tenq.py — income statement from 10-Q HTML tables, the quarterly tier for 2001-2006.

Covers Q1-Q3; fundamentals.py derives Q4 from item6's annual total. A 10-Q table has a two-row
header ("Three Months Ended" blocks over dates), unlike Item 6's single row of years, hence a
separate parser. Reg S-X captions sit outside the <table>, so tables are located by that header.

Parsed: net_revenue, net_income, cost_of_revenue, which are printed as discrete 3-month figures.
Not parsed: cash-flow items (cumulative year-to-date) and balance-sheet items (another table
shape; item6 has them annually).
"""

import io
import re

import pandas as pd

from . import cover_page, http
from .selected_financial_data import (
    _is_caption_only_row, _normalize_label, _row_text, _row_values, _UNITS_RE, detect_unit_multiplier,
)
from ..ratios import compute_ratios

# only filings from this window are downloaded
TENQ_ERA_START = "2001-01-01"
TENQ_ERA_END = "2007-12-31"

_LENGTH_WORDS = {"THREE": 3, "SIX": 6, "NINE": 9, "TWELVE": 12}
_LENGTH_RE = re.compile(r"\b(THREE|SIX|NINE|TWELVE)\s+MONTHS\s+ENDED\b")
_YEAR_ENDED_RE = re.compile(r"\bYEAR\s+ENDED\b")
_DATE_LIKE_RE = re.compile(r"[A-Za-z]{3,}\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}/\d{1,2}/\d{2,4}")

# Matched exactly first, then as substrings. Item 6's aliases ("basic", "declared") are too short
# for a full statement.
ROW_ALIASES = {
    "net_revenue": ["net sales", "net revenue", "total revenue", "total net sales", "total revenues"],
    "net_income": ["net income", "net earnings", "net loss"],
    "cost_of_revenue": ["cost of sales", "cost of revenue", "cost of goods sold"],
}

_INCOME_KEYWORDS = ("NET SALES", "NET REVENUE", "TOTAL REVENUE", "COST OF SALES", "COST OF REVENUE")


def _row_period_lengths(row: pd.Series) -> list[int | None]:
    out = []
    for c in row.tolist():
        s = str(c).upper()
        m = _LENGTH_RE.search(s)
        if m:
            out.append(_LENGTH_WORDS[m.group(1)])
        elif _YEAR_ENDED_RE.search(s):
            out.append(12)
        else:
            out.append(None)
    return out


def _row_dates(row: pd.Series) -> list[pd.Timestamp | None]:
    out = []
    for c in row.tolist():
        s = str(c).strip()
        if not _DATE_LIKE_RE.search(s):
            out.append(None)
            continue
        ts = pd.to_datetime(s, errors="coerce")
        out.append(ts if pd.notna(ts) else None)
    return out


def parse_period_header(table: pd.DataFrame) -> list[tuple[int, pd.Timestamp]]:
    """One (months, period_end) per period block, left to right, from a period-length row followed
    by a dates row. Repeated cells from colspans are collapsed.

    Column positions aren't tracked: data rows don't line up with the header, so
    extract_statement maps the Nth value to the Nth block.
    """
    length_row = dates_row = None
    for _, row in table.head(5).iterrows():
        lengths = _row_period_lengths(row)
        if length_row is None and sum(v is not None for v in lengths) >= 2:
            length_row = lengths
            continue
        if length_row is not None:
            dates = _row_dates(row)
            if sum(v is not None for v in dates) >= 2:
                dates_row = dates
                break
    if length_row is None or dates_row is None:
        return []

    blocks: list[tuple[int, pd.Timestamp]] = []
    for months, date in zip(length_row, dates_row):
        if months is None or date is None:
            continue
        pair = (months, date)
        if not blocks or blocks[-1] != pair:
            blocks.append(pair)
    return blocks


def find_statement_table(tables: list[pd.DataFrame], keywords: tuple[str, ...]) -> pd.DataFrame | None:
    """The table that looks most like a period-blocked statement: most period blocks, then most
    keywords, then most rows. None if there is no candidate."""
    best, best_score = None, (0, 0, 0)
    for df in tables:
        if df.shape[1] < 3:
            continue
        blocks = parse_period_header(df)
        if len(blocks) < 2:
            continue
        # Skip percentage-of-revenue tables: same header and labels, but "%" cells outnumber "$".
        symbols = [str(c).strip() for c in df.to_numpy().flatten()]
        if symbols.count("%") > symbols.count("$"):
            continue
        # HTML entities leave double spaces ("Cost of  sales")
        firstcol = re.sub(r"\s+", " ", _row_text(df.iloc[:, 0])).upper()
        score = sum(k in firstcol for k in keywords)
        if score < 1:
            continue
        key = (len(blocks), score, df.shape[0])
        if key > best_score:
            best, best_score = df, key
    return best


def _table_unit_multiplier(table: pd.DataFrame, doc_text: str) -> float:
    """Unit from the table's own caption, else from the document. A caption row is one with no
    numeric data of its own; its wording doesn't identify it."""
    caption_rows = table[table.apply(_is_caption_only_row, axis=1)]
    table_text = " ".join(str(c) for c in caption_rows.to_numpy().flatten())
    if _UNITS_RE.search(table_text):
        return detect_unit_multiplier(table_text, prefer_first=True)
    return detect_unit_multiplier(doc_text)


def extract_statement(table: pd.DataFrame, unit_multiplier: float = 1.0) -> dict[tuple[pd.Timestamp, int], dict]:
    """{(period_end, months): {line_item: value}}. Exact labels are matched before substrings, and
    an assigned item is never overwritten."""
    blocks = parse_period_header(table)
    if not blocks:
        return {}
    n = len(blocks)
    out = {(end, months): {} for months, end in blocks}
    rows = [(_normalize_label(row.iloc[0]), row) for _, row in table.iterrows()]

    def assign(label_test):
        for item, aliases in ROW_ALIASES.items():
            if any(item in v for v in out.values()):
                continue  # already assigned by a higher-priority pass
            for label, row in rows:
                if label and label_test(label, aliases):
                    vals = _row_values(row.iloc[1:], n)
                    for (months, end), v in zip(blocks, vals):
                        if v is not None:
                            out[(end, months)][item] = v * unit_multiplier
                    break

    assign(lambda label, aliases: label in aliases)
    assign(lambda label, aliases: any(a in label for a in aliases))
    return {k: v for k, v in out.items() if v}


def _current_quarter_items(three_month_blocks: dict[tuple, dict]) -> tuple[pd.Timestamp, dict] | None:
    """The 3-month block with the latest end date. The other one is the prior-year comparative."""
    if not three_month_blocks:
        return None
    key = max(three_month_blocks, key=lambda k: k[0])
    return key[0], three_month_blocks[key]


def build_cik_history(cik: int, filings: pd.DataFrame) -> pd.DataFrame:
    """Every 10-Q of one CIK in this era, one row per quarter with the filing's own 3-month
    figures. The earliest filing for a period wins (as first reported)."""
    cik_filings = filings[(filings["cik"] == cik) & (filings["form_type"].str.startswith("10-Q"))
                           & (filings["date_filed"] >= TENQ_ERA_START) & (filings["date_filed"] <= TENQ_ERA_END)]
    rows = []
    for row in cik_filings.itertuples():
        resp = http.get(f"https://www.sec.gov/Archives/{row.filename}")
        if resp is None:
            continue
        try:
            tabs = pd.read_html(io.StringIO(resp.text))
        except Exception:
            # malformed HTML raises more than ValueError, and old .txt filings have no tables
            continue
        if not tabs:
            continue

        table = find_statement_table(tabs, _INCOME_KEYWORDS)
        if table is None:
            continue
        um = _table_unit_multiplier(table, resp.text)
        three_mo = {k: v for k, v in extract_statement(table, um).items() if k[1] == 3}
        cur = _current_quarter_items(three_mo)
        if cur is None:
            continue
        end, items = cur
        if "net_revenue" not in items:
            continue
        shares_outstanding, shares_outstanding_asof = cover_page.extract_shares_outstanding(
            resp.text, row.date_filed)
        rows.append({**items, "end": end, "period_months": 3,
                     "flows_derived": 0, "flows_defined": 1,
                     "fundamentals_available_date": row.date_filed,
                     "tenq_form": row.form_type, "tenq_filename": row.filename,
                     "shares_outstanding": shares_outstanding,
                     "shares_outstanding_asof": shares_outstanding_asof})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["cik"] = cik
    df = (df.sort_values("fundamentals_available_date")
            .drop_duplicates(subset="end", keep="first")
            .sort_values("end")
            .reset_index(drop=True))
    ratios = df.apply(lambda r: compute_ratios(r.to_dict()), axis=1, result_type="expand")
    df[ratios.columns] = ratios
    return df
