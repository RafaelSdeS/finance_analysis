"""sec/selected_financial_data.py — the "Item 6" tier, filling 2001-2006.

Item 6 of a 10-K was "Selected Financial Data": a 5-year summary table (revenue, net income,
EPS, total assets...) required by Reg S-K Item 301 until 2021. Scraping it closes the gap
between the EX-27 tier (1995-2000) and XBRL (2007+). "item6" is the short name used across the
codebase. Consecutive filings overlap by ~4 years, so most figures can be cross-checked.

Finding the table is the hard part: a 10-K can yield over 300 pandas.read_html tables. Values
are read by position (Nth number in the row = Nth year in the header), because filings
interleave "$" cells and NaN spacers inconsistently.
"""

import io
import logging
import re

import pandas as pd

from . import cover_page, http
from ..ratios import compute_ratios

log = logging.getLogger("sec")

_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
# Curly right-single-quote (U+2019) shows up in "Stockholders' equity" etc.
_APOSTROPHE = re.compile("’")

# The units caption usually sits in the text around the table, not in its cells. Two phrasings
# occur: "in millions" and "millions of dollars". Per-share rows are never in caption units,
# even when every other row is.
_UNITS_RE = re.compile(r"in\s+(thousands|millions|billions)\b|\b(thousands|millions|billions)\s+of\s+dollars\b", re.I)
_UNIT_MULTIPLIER = {"thousands": 1e3, "millions": 1e6, "billions": 1e9}
_PER_SHARE_ITEMS = {"eps_basic", "eps_diluted", "dividends_per_share"}

# A "(3)"-style footnote marker in its own cell, present for some years of a row only. It looks
# like a small negative number, so _row_values strips it only when the row has too many tokens.
_FOOTNOTE_RE = re.compile(r"^\(\d{1,2}\)$")

# Alignment artifact ($ sign, blank, NaN as string), never a real year column.
def _is_spacer(cell: str) -> bool:
    s = cell.strip()
    if not s or s in ("$", "nan", "NaN"):
        return True
    return not s.strip("()").replace(",", "").replace("$", "").strip()


# An explicit "not reported" marker, which does occupy a year column. An allowlist, not "any
# non-spacer text": some rows repeat their label in the next cell (a colspan artifact), and
# counting that as a slot would shift every year by one. Dash runs can be any length.
_PLACEHOLDER_RE = re.compile(r"^(-+|–+|—+|n\.?/?a\.?|nm|n\.m\.)$", re.I)


def _is_placeholder(cell: str) -> bool:
    return bool(_PLACEHOLDER_RE.match(cell.strip().strip("()")))


def detect_unit_multiplier(text: str, prefer_first: bool = False) -> float:
    """Scale factor from the units caption ("(in millions)" etc.), 1.0 if none found.

    A whole filing mentions units many times, so take the most frequent. `prefer_first=True`,
    for a single table's own text, takes the first mention: the governing caption comes before
    any per-row exception ("(In millions, ...)" and later "shares (in thousands)").
    """
    hits = [(m.group(1) or m.group(2)).lower() for m in _UNITS_RE.finditer(text)]
    if not hits:
        return 1.0
    if prefer_first:
        return _UNIT_MULTIPLIER[hits[0]]
    mode = max(set(hits), key=hits.count)
    return _UNIT_MULTIPLIER[mode]

# Filings whose 5-year lookback can cover 2001-2006. Bounded so a company's entire filing
# history isn't fetched for a handful of years.
GAP_ERA_START = "2001-01-01"
GAP_ERA_END = "2008-12-31"

# Backstop against mis-parsed years. One absurd fiscal_year corrupts the whole CIK:
# fundamentals.py derives a company-wide year offset from any row that looks impossible.
_FISCAL_YEAR_MIN = 1990
_FISCAL_YEAR_MAX = 2010

ROW_ALIASES = {
    "net_revenue": ["net revenue", "net sales", "total revenue", "total revenues"],
    "net_income": ["net income", "net earnings"],
    "total_assets": ["total assets"],
    "total_debt": ["long-term debt", "long term debt"],
    "equity": ["stockholders' equity", "shareowners' equity", "shareholders' equity", "total equity"],
    "dividends_per_share": ["declared"],
    "eps_basic": ["basic"],
    "eps_diluted": ["diluted"],
}


def _row_text(series: pd.Series) -> str:
    return " ".join(str(x) for x in series.tolist())


def _is_caption_only_row(row: pd.Series, years: tuple[str, ...] | list[str] = ()) -> bool:
    """Whether this row is a table-wide caption, i.e. carries no financial data of its own.
    Either the caption fills the label cell and the rest is blank, or it repeats across
    non-numeric cells. A units phrase on a row WITH data ("shares outstanding, in thousands")
    is local to that row.

    Numbers equal to one of `years` (this table's detected year columns) don't count as data,
    because a compact table can merge caption and year header. Don't widen that to any
    1900-2099 integer: small share counts fall in that range.
    """
    year_ints = {int(y) for y in years}
    for c in row.iloc[1:]:
        v = _parse_value(str(c))
        if v is not None and not (v.is_integer() and int(v) in year_ints):
            return False
    return True


def _normalize_label(s: str) -> str:
    # Whitespace is collapsed because real labels contain artifacts such as "Cost of  sales".
    return re.sub(r"\s+", " ", _APOSTROPHE.sub("'", str(s))).strip().lower()


def _year_header_row(df: pd.DataFrame) -> list[str]:
    """Years in whichever of the first 3 rows has the most, left to right, without repeats
    (a year can span merged cells).

    Row by row, never flattened together: data values can look like years ("$2,014", "119069").
    Rows containing "$" are skipped for the same reason; real tables list years bare.
    """
    best: list[str] = []
    for _, row in df.head(3).iterrows():
        cells = [str(c) for c in row.tolist()]
        if any("$" in c for c in cells):
            continue
        years: list[str] = []
        for c in cells:
            m = _YEAR_RE.search(c)
            if m and m.group() not in years:
                years.append(m.group())
        if len(years) > len(best):
            best = years
    return best


def find_selected_financial_data_table(tables: list[pd.DataFrame]) -> pd.DataFrame | None:
    """The most likely Item 6 table among all of a filing's tables, or None.

    Needs at least 3 years and 1 core keyword in the first column. Three, not the 5 the rule
    requires, because pandas sometimes fragments the table (Intel 2007); chaining filings
    recovers the rest.

    Ranked by year count, then keywords, then row count. Years come first because a 3-year
    segment table can spell out more keywords than the real 5-year one, which may label its
    row just "Assets" (Zions 2005).
    """
    best, best_score = None, (0, 0, 0)
    for df in tables:
        if df.shape[1] < 3:
            continue
        years = _year_header_row(df)
        if len(years) < 3:
            continue
        firstcol = _row_text(df.iloc[:, 0]).upper()
        score = sum(k.upper() in firstcol for k in
                    ("TOTAL ASSETS", "NET INCOME", "NET REVENUE", "NET SALES", "REVENUE"))
        if score < 1:
            continue
        key = (len(years), score, df.shape[0])
        if key > best_score:
            best, best_score = df, key
    return best


# The Item 6 heading, tolerating HTML noise in both gaps (anchors, literal "&nbsp;"). The
# caption phrase is required: a bare "Item 6" also matches "Item 601 of Regulation S-K".
_ITEM6_HEADING_RE = re.compile(r"item.{0,20}?6\b.{0,200}?selected\s+financial\s+data", re.I | re.S)


def _item6_heading_text(text: str, window: int = 2000) -> str:
    """Text between the Item 6 heading and the next <TABLE> (at most `window` chars), where the
    units caption usually sits. Empty if there is no heading.

    The table of contents matches the heading too, so prefer the first match whose window
    states a unit, and fall back to the first match. Callers still check _UNITS_RE.
    """
    matches = list(_ITEM6_HEADING_RE.finditer(text))
    if not matches:
        return ""
    windows = []
    for m in matches:
        tail = text[m.end():m.end() + window]
        table_start = re.search(r"<table", tail, re.I)
        windows.append(tail[:table_start.start()] if table_start else tail)
    return next((w for w in windows if _UNITS_RE.search(w)), windows[0])


def _find_year_columns(df: pd.DataFrame) -> list[str]:
    """Years of the header row, in column order (see _year_header_row)."""
    return _year_header_row(df)


def _parse_value(s) -> float | None:
    s = str(s).strip()
    if not s or s in ("$", "nan", "NaN"):
        return None
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()").replace(",", "").replace("$", "").strip()
    if not s:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return -val if neg else val


def _row_values(row: pd.Series, n_years: int) -> list[float | None]:
    """The row's first n_years values by position, None where not reported.

    A row should have exactly n_years tokens, and one too many or too few shifts every later
    year. So:
      - "-" or "N/A" cells keep their position as None;
      - with too many tokens, first collapse adjacent equal values (colspan duplicates), then
        drop footnote markers like "(3)" if that gives exactly n_years. Rows that already
        align are untouched, since "(3)" may be a real negative there.
    """
    # A negative can be split across cells: "(25" + ")". Rejoin it, or the loss reads as profit.
    raw_cells = [str(c).strip() for c in row if not pd.isna(c)]
    merged_cells: list[str] = []
    i = 0
    while i < len(raw_cells):
        cell = raw_cells[i]
        if cell.startswith("(") and not cell.endswith(")"):
            if i + 1 < len(raw_cells) and raw_cells[i + 1].startswith(")"):
                merged_cells.append(cell + raw_cells[i + 1])
                i += 2
                continue
            # same, with the open part duplicated by a colspan: "(8" + "(8" + ")"
            if (i + 2 < len(raw_cells) and raw_cells[i + 1] == cell
                    and raw_cells[i + 2].startswith(")")):
                merged_cells.append(cell + raw_cells[i + 2])
                i += 3
                continue
        merged_cells.append(cell)
        i += 1

    tokens: list[tuple[str, float | None]] = []
    for cell in merged_cells:
        if _is_spacer(cell):
            continue
        v = _parse_value(cell)
        if v is not None:
            tokens.append((cell, v))
        elif _is_placeholder(cell):
            tokens.append((cell, None))
        # else: stray text such as a duplicated label, not a slot
    if len(tokens) > n_years:
        deduped: list[tuple[str, float | None]] = []
        i = 0
        while i < len(tokens):
            if (i + 1 < len(tokens) and tokens[i][1] is not None
                    and tokens[i][1] == tokens[i + 1][1]):
                deduped.append(tokens[i])
                i += 2
            else:
                deduped.append(tokens[i])
                i += 1
        if len(deduped) < len(tokens):
            tokens = deduped
    if len(tokens) > n_years:
        kept = [(s, v) for s, v in tokens if not _FOOTNOTE_RE.match(s)]
        if len(kept) == n_years:
            tokens = kept
    vals = [v for _, v in tokens][:n_years]
    return vals + [None] * (n_years - len(vals))


def extract_years(table: pd.DataFrame, unit_multiplier: float = 1.0) -> dict[str, dict[str, float]]:
    """The Item 6 table -> {year: {line_item: value}}.

    Aliases match exactly first, then as substrings, and never overwrite: "Diluted" (EPS) must
    win over "Weighted average diluted common shares outstanding". `unit_multiplier` applies to
    every item except _PER_SHARE_ITEMS.
    """
    years = _find_year_columns(table)
    if not years:
        return {}
    out = {y: {} for y in years}
    rows = [(_normalize_label(row.iloc[0]), row) for _, row in table.iterrows()]

    def assign(label_test):
        for item, aliases in ROW_ALIASES.items():
            if any(item in out[y] for y in years):
                continue  # already assigned by a higher-priority pass
            scale = 1.0 if item in _PER_SHARE_ITEMS else unit_multiplier
            for label, row in rows:
                if label and label_test(label, aliases):
                    vals = _row_values(row.iloc[1:], len(years))
                    for y, v in zip(years, vals):
                        if v is not None:
                            out[y][item] = v * scale
                    break

    assign(lambda label, aliases: label in aliases)                       # exact match
    assign(lambda label, aliases: any(a in label for a in aliases))       # substring fallback
    return {y: v for y, v in out.items() if v}


def build_cik_history(cik: int, filings: pd.DataFrame) -> pd.DataFrame:
    """Item 6 history for one CIK, chained from every 10-K in the gap era. The EARLIEST filing
    per fiscal year wins (as first reported), like the other tiers."""
    cik_filings = filings[(filings["cik"] == cik) & (filings["form_type"].str.startswith("10-K"))
                           & (filings["date_filed"] >= GAP_ERA_START) & (filings["date_filed"] <= GAP_ERA_END)]
    rows = []
    for row in cik_filings.itertuples():
        resp = http.get(f"https://www.sec.gov/Archives/{row.filename}")
        if resp is None:
            continue
        try:
            tabs = pd.read_html(io.StringIO(resp.text))
        except Exception:
            # read_html raises more than ValueError on malformed HTML (IndexError too). Skip
            # the filing: an uncaught error would discard the CIK's other tiers as well.
            continue
        table = find_selected_financial_data_table(tabs)
        if table is None:
            continue
        # Units, from the most to the least specific source: a table-wide caption row (see
        # _is_caption_only_row), the text between the Item 6 heading and the table, then the
        # whole filing. The last can be wrong, because other statements in the same submission
        # may use another unit and outnumber this one.
        table_years = _find_year_columns(table)
        caption_rows = table[table.apply(lambda r: _is_caption_only_row(r, table_years), axis=1)]
        table_text = " ".join(str(c) for c in caption_rows.to_numpy().flatten())
        heading_text = _item6_heading_text(resp.text)
        if _UNITS_RE.search(table_text):
            unit_multiplier = detect_unit_multiplier(table_text, prefer_first=True)
        elif _UNITS_RE.search(heading_text):
            unit_multiplier = detect_unit_multiplier(heading_text, prefer_first=True)
        else:
            unit_multiplier = detect_unit_multiplier(resp.text)
        # The cover page's share count describes the current year only, so it isn't attached
        # to the table's older years.
        shares_outstanding, shares_outstanding_asof = cover_page.extract_shares_outstanding(
            resp.text, row.date_filed)
        years_items = extract_years(table, unit_multiplier)
        current_year = max((int(y) for y in years_items), default=None)
        for year_str, items in years_items.items():
            year = int(year_str)
            if not (_FISCAL_YEAR_MIN <= year <= _FISCAL_YEAR_MAX):
                continue
            ratios = compute_ratios(items)
            row_dict = {**items, **ratios, "fiscal_year": year,
                        "fundamentals_available_date": row.date_filed,
                        "item6_form": row.form_type, "item6_filename": row.filename}
            if year == current_year:
                row_dict["shares_outstanding"] = shares_outstanding
                row_dict["shares_outstanding_asof"] = shares_outstanding_asof
            rows.append(row_dict)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["cik"] = cik
    # Item 6 is annual by definition. period_months/flows_* are shared by every tier.
    df["period_months"] = pd.array([12] * len(df), dtype="Int8")
    df["flows_derived"] = pd.Series(0, index=df.index, dtype="int8")
    df["flows_defined"] = pd.Series(1, index=df.index, dtype="int8")
    return (df.sort_values("fundamentals_available_date")
              .drop_duplicates(subset="fiscal_year", keep="first")
              .sort_values("fiscal_year")
              .reset_index(drop=True))
