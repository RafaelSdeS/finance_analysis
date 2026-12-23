"""sec/cover_page.py — shares outstanding from a 10-K/10-Q cover page, for the pre-2009 tiers.

XBRL only carries share counts from 2009. Every filing's cover page states them, and the other
tiers already download that text, so this costs no requests. Electronic filing became mandatory
in 1996; there is nothing to parse before 1993.

Templates (samples from real filings, except the third, which is standard boilerplate):
    "119,891,418 shares of Common Stock Issued and Outstanding as of ..."       AAPL 10-K 1994
    "(6,792,598,170 shares outstanding at February 28, 2002)"                   XOM 10-K 2002
    "As of [date], there were N shares of common stock outstanding."
    "Outstanding as of March 31, 2003" over "Common stock ... 6,679,390,610"    XOM 10-Q 2003

With several share classes only the first match is returned: summing would be wrong when only
one of them trades.
"""

import re

import pandas as pd

# The cover page fits well within this. Further in, "shares ... outstanding" appears in unrelated
# contexts (beneficial ownership, stock plans).
_COVER_WINDOW = 40_000

_NUM = r"([\d,]{4,})"
_DATE = r"([A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4})"

# Tried in order; the first match wins. Groups are (shares, date), or (date, shares) for the
# indices in _DATE_FIRST.
_PATTERNS = [
    re.compile(_NUM + r"\s+shares\s+of\b[^.\n]{0,80}?\bOutstanding\s+as\s+of\s+" + _DATE, re.I),
    re.compile(_NUM + r"\s+shares\s+outstanding\s+(?:at|as\s+of)\s+" + _DATE, re.I),
    re.compile(r"as\s+of\s+" + _DATE + r",?\s+there\s+were\s+" + _NUM
               + r"\s+shares\b[^.\n]{0,120}?\boutstanding\b", re.I),
    re.compile(r"Outstanding\s+as\s+of\s+" + _DATE + r"[\s\S]{0,400}?Common\s+[Ss]tock[^\n]{0,60}?" + _NUM, re.I),
]
_DATE_FIRST = {2, 3}

_MIN_SHARES, _MAX_SHARES = 1_000, 1e12
_MAX_ASOF_LAG_DAYS = 270  # a cover-page "as of" date is always shortly BEFORE its own filing


def _to_shares(s: str) -> float:
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return float("nan")


def extract_shares_outstanding(text: str | None, filing_date) -> tuple[float, pd.Timestamp]:
    """(shares, as-of date) from the cover page, or (nan, NaT) when no template matches or the
    values are implausible. The date must fall within [-5, +270] days before `filing_date`, which
    rejects stray dates from boilerplate."""
    if not text:
        return float("nan"), pd.NaT
    window = text[:_COVER_WINDOW]
    filing_date = pd.Timestamp(filing_date)
    for i, pat in enumerate(_PATTERNS):
        for m in pat.finditer(window):
            if i in _DATE_FIRST:
                date_str, num_str = m.group(1), m.group(2)
            else:
                num_str, date_str = m.group(1), m.group(2)
            shares = _to_shares(num_str)
            if not (_MIN_SHARES <= shares <= _MAX_SHARES):
                continue
            asof = pd.to_datetime(date_str, errors="coerce")
            if pd.isna(asof):
                continue
            lag = (filing_date - asof).days
            if not (-5 <= lag <= _MAX_ASOF_LAG_DAYS):
                continue
            return shares, asof
    return float("nan"), pd.NaT
