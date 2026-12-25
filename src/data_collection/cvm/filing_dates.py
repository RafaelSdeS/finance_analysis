"""
cvm/filing_dates.py — the date CVM received each quarterly filing (DT_RECEB).

Stage 2 shows fundamentals only from this date. The statutory deadline isn't enough: the median
filing takes 44 days, but ~9% of companies are late, some by over a year.

Output: data/raw/br/filing_dates/filing_dates.parquet, with cnpj (digits only), cvm_code,
reference_date, received_date, report_type. Only the years that may still change are downloaded again:
    python -m src.data_collection.br.pipeline --mode update --steps filing_dates
"""

import logging
from datetime import date

import pandas as pd

from .. import config
from ..storage import write_parquet
from . import http

log = logging.getLogger("cvm")

OUTPUT_PATH = config.BR_RAW_DIR / "filing_dates/filing_dates.parquet"


def _fetch_year(report_type: str, year: int) -> pd.DataFrame | None:
    """One year's ITR/DFP register -> (cnpj, cvm_code, reference_date, received_date, report_type).
    None when the year isn't published or its register is empty."""
    zf = http.fetch_zip(report_type, year)
    rows = [] if zf is None else http.read_csv(zf, f"{report_type.lower()}_cia_aberta_{year}.csv")
    if not rows:
        return None

    df = pd.DataFrame({
        "cnpj": [http.digits(r.get("CNPJ_CIA")) for r in rows],
        "cvm_code": [r.get("CD_CVM", "") for r in rows],
        "reference_date": pd.to_datetime([r.get("DT_REFER", "") for r in rows], errors="coerce"),
        "received_date": pd.to_datetime([r.get("DT_RECEB", "") for r in rows], errors="coerce"),
    }).dropna(subset=["reference_date", "received_date"])
    corrupted = df["received_date"] < df["reference_date"]
    if corrupted.any():
        log.warning("%s %d: dropping %d rows received before the quarter ended", report_type, year, corrupted.sum())
        df = df[~corrupted]
    if df.empty:
        return None

    # First public availability: the earliest receipt across versions. Later ones are
    # restatements; the market saw the numbers at the first.
    df = df.groupby(["cnpj", "cvm_code", "reference_date"], as_index=False)["received_date"].min()
    df["report_type"] = report_type
    return df


def collect_filing_dates() -> pd.DataFrame:
    result = pd.read_parquet(OUTPUT_PATH) if OUTPUT_PATH.exists() else pd.DataFrame({
        "cnpj": pd.Series(dtype=str), "cvm_code": pd.Series(dtype=str),
        "reference_date": pd.Series(dtype="datetime64[ns]"),
        "received_date": pd.Series(dtype="datetime64[ns]"), "report_type": pd.Series(dtype=str)})
    covered = set(zip(result["report_type"], result["reference_date"].dt.year))

    for report_type in ("ITR", "DFP"):
        for year in range(http.START_YEAR, date.today().year + 1):
            if (report_type, year) in covered and not http.may_still_change(year):
                continue
            df = _fetch_year(report_type, year)
            if df is None:
                continue
            replaced = (result["report_type"] == report_type) & (result["reference_date"].dt.year == year)
            result = (pd.concat([result[~replaced], df], ignore_index=True)
                        .drop_duplicates(["cnpj", "reference_date", "report_type"], keep="last")
                        .sort_values(["cnpj", "reference_date"])
                        .reset_index(drop=True))
            write_parquet(result, OUTPUT_PATH)  # after every year, so an interruption loses nothing
            log.info("%s %d: %d filings", report_type, year, len(df))

    log.info("filing_dates: %d filings, %d companies, %s to %s -> %s", len(result), result["cnpj"].nunique(),
             result["reference_date"].min(), result["reference_date"].max(), OUTPUT_PATH)
    return result
