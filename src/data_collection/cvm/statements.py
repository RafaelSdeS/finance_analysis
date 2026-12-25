"""cvm/statements.py — DFP/ITR DRE+BPA+BPP(+DFC) -> one wide quarterly frame per cnpj."""

import logging
import re
from functools import partial

import pandas as pd

from .. import config
from . import http

log = logging.getLogger("cvm")

# These codes mean the same in the corporate and the bank layouts. EBIT and net income don't;
# see dre_column().
DRE_ACCOUNTS = {
    "3.01": "net_revenue",
    "3.03": "gross_profit",
}
# Only the top-line codes are universal. About 17 banks use another balance-sheet layout: equity
# at 2.07 instead of 2.03, and no current/non-current split. So everything below is matched by
# description too, and comes out NaN where the concept doesn't exist.
BPA_ACCOUNTS = {"1": "total_assets"}
BPP_ACCOUNTS = {}  # nothing we use is code-stable
_EQUITY_RE = re.compile(r"patrim[oô]nio.*l[ií]quido", re.I)
_CURRENT_RE = re.compile(r"circulante", re.I)
_DEBT_RE = re.compile(r"empr[eé]stimo|financiamento|dep[oó]sito", re.I)
_CASH_RE = re.compile(r"caixa|equivalente|aplica[cç]", re.I)
FLOW_COLS = ["net_revenue", "gross_profit", "ebit", "net_income"]  # balances are point-in-time
# depr_amort is separate: ITR cash flow is cumulative from Jan 1, with no single-quarter row.

# The income statement has two incompatible layouts, and the code alone can't tell them apart:
#
#   code   corporate                                bank
#   3.05   Res. Antes do Res. Financeiro (EBIT)     Resultado antes dos Tributos (NOT EBIT)
#   3.09   Res. Líquido das Oper. Continuadas       Lucro/Prejuízo Consolidado do Período
#   3.11   Lucro/Prejuízo Consolidado do Período    Lucro ou Prejuízo Líquido Consolidado
#   3.13   —                                        Lucro/Prejuízo Consolidado do Período
#
# Hence the match on description. Banks have no EBIT line, so theirs is NaN.
_NET_INCOME_RE = re.compile(r"lucro.*preju[ií]zo.*per[ií]odo", re.I)
_EBIT_RE = re.compile(r"antes do resultado financeiro", re.I)
# D&A line of the indirect-method cash flow. Its code varies by filer, so match by description.
# Direct-method filers (~2%) don't report it: NaN.
_DA_RE = re.compile(r"deprecia[cç][aã]o", re.I)


def dre_column(code: str, desc: str) -> str | None:
    """One DRE row -> our column name, or None to skip. Top-level codes only (`3.NN`)."""
    if code.count(".") != 1 or not code.startswith("3."):
        return None
    if _NET_INCOME_RE.search(desc):        # 3.09 / 3.11 / 3.13 depending on layout
        return "net_income"
    if code in DRE_ACCOUNTS:
        return DRE_ACCOUNTS[code]
    if code == "3.05" and _EBIT_RE.search(desc):  # corporate only; banks -> NaN
        return "ebit"
    return None


def dfc_column(code: str, desc: str) -> str | None:
    """One DFC_MI row -> our column name, or None to skip."""
    if code.startswith("6.01.01.") and _DA_RE.search(desc):
        return "depr_amort"
    return None


def bpa_column(code: str, desc: str) -> str | None:
    """One BPA (assets) row -> our column name, or None to skip."""
    if code in BPA_ACCOUNTS:
        return BPA_ACCOUNTS[code]
    if code == "1.01" and _CURRENT_RE.search(desc):
        return "current_assets"
    if code == "1.01.01" and _CASH_RE.search(desc):
        return "cash_caixa"
    if code == "1.01.02" and _CASH_RE.search(desc):
        return "cash_aplic"
    return None


def bpp_column(code: str, desc: str) -> str | None:
    """One BPP (liabilities+equity) row -> our column name, or None to skip."""
    if code.count(".") == 1 and code.startswith("2.") and _EQUITY_RE.search(desc):
        return "equity"  # usually 2.03, 2.07/2.08 in the alternative bank layout
    if code == "2.01" and _CURRENT_RE.search(desc):
        return "current_liabilities"
    if code == "2.01.04" and _DEBT_RE.search(desc):
        return "debt_st"
    if code == "2.02.01" and _DEBT_RE.search(desc):
        return "debt_lt"
    return None


def _parse_year(zf, year: int, doc: str) -> pd.DataFrame | None:
    """One year's DRE+BPA+BPP+DFC_MI as long rows: cnpj, reference_date, col, value. Consolidated
    figures win over individual ones.

    depr_amort stays cumulative here; load_statements() turns it into quarters, which needs the
    whole year.
    """
    frames = []
    for stmt in ("DRE", "BPA", "BPP", "DFC_MI"):
        for scope in ("con", "ind"):
            recs = http.read_csv(zf, f"{doc.lower()}_cia_aberta_{stmt}_{scope}_{year}.csv")
            if not recs:
                continue
            rows = []
            for r in recs:
                code = r.get("CD_CONTA", "")
                desc = r.get("DS_CONTA", "") or ""
                if stmt == "DRE":
                    col = dre_column(code, desc)
                elif stmt == "DFC_MI":
                    col = dfc_column(code, desc)
                elif stmt == "BPA":
                    col = bpa_column(code, desc)
                else:
                    col = bpp_column(code, desc)
                if col is None or r.get("ORDEM_EXERC") != "ÚLTIMO":
                    continue
                # ITR income statements carry quarter and year-to-date rows; keep the quarter.
                if stmt == "DRE" and doc.upper() == "ITR":
                    ini, fim = r.get("DT_INI_EXERC", ""), r.get("DT_FIM_EXERC", "")
                    if ini and fim:
                        span = (pd.Timestamp(fim) - pd.Timestamp(ini)).days
                        if span > 95:
                            continue
                try:
                    value = float(r.get("VL_CONTA", "") or 0)
                except ValueError:
                    continue
                if r.get("ESCALA_MOEDA") == "UNIDADE":
                    value /= 1000.0  # normalize to thousands
                rows.append({
                    "cnpj": http.digits(r.get("CNPJ_CIA")),
                    "reference_date": r.get("DT_REFER"),
                    "col": col,
                    "value": value,
                    "code": code,
                    "scope": scope,
                })
            if rows:
                frames.append(pd.DataFrame(rows))

    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    # Consolidated first; then the highest account code, because when several lines match net
    # income the last one is the bottom line.
    df["scope"] = pd.Categorical(df["scope"], categories=["con", "ind"], ordered=True)
    df = (df.sort_values(["scope", "code"], ascending=[True, False])
            .drop_duplicates(["cnpj", "reference_date", "col"], keep="first")
            .drop(columns=["scope", "code"]))
    df["report_type"] = doc.upper()
    df["reference_date"] = pd.to_datetime(df["reference_date"], errors="coerce")
    return df.dropna(subset=["reference_date"])


def collect_statements() -> None:
    """Quarterly (ITR) and annual (DFP) statements, one cached parquet per document and year."""
    for doc in ("ITR", "DFP"):
        http.refresh_years(doc, f"stmt_{doc.lower()}", partial(_parse_year, doc=doc))


def _add_fiscal_year(itr: pd.DataFrame, dfp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both frames with `fy`, the month the fiscal year ends in (as year*12 + month), and `fq`, the
    quarter within it. An ITR takes the year-end month of the company's next annual report, or of
    its last one when the next isn't out yet; December when there is none at all."""
    ends = dfp[["cnpj", "reference_date"]].assign(end_month=dfp["reference_date"].dt.month).sort_values("reference_date")
    itr = itr.sort_values("reference_date")
    end_month = pd.Series(float("nan"), index=itr.index)
    for direction in ("forward", "backward"):
        found = pd.merge_asof(itr[["cnpj", "reference_date"]], ends, on="reference_date", by="cnpj",
                              direction=direction)["end_month"]
        end_month = end_month.fillna(pd.Series(found.to_numpy(), index=itr.index))
    end_month = end_month.fillna(12)

    month = itr["reference_date"].dt.month
    months_left = (end_month - month) % 12
    itr = itr.assign(fy=itr["reference_date"].dt.year * 12 + month + months_left, fq=4 - months_left / 3)
    dfp = dfp.assign(fy=dfp["reference_date"].dt.year * 12 + dfp["reference_date"].dt.month, fq=4.0)
    return itr, dfp


def load_statements() -> pd.DataFrame:
    """All cached years as one row per cnpj+reference_date. Fourth-quarter flow = annual − the three
    interim quarters of the same FISCAL year, NaN when one is missing. Balance items are
    point-in-time."""
    files = sorted(config.CVM_DIR.glob("stmt_*.parquet"))
    if not files:
        raise RuntimeError("no statement caches — run collect_statements() first")
    long = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    wide = (long.pivot_table(index=["cnpj", "reference_date", "report_type"],
                             columns="col", values="value", aggfunc="first")
                .reset_index())
    itr, dfp = _add_fiscal_year(wide[wide["report_type"] == "ITR"], wide[wide["report_type"] == "DFP"])

    # the DFP row becomes the fourth quarter
    flows = [c for c in FLOW_COLS if c in wide.columns]
    interim = itr[itr["fq"].isin([1, 2, 3])].groupby(["cnpj", "fy"])[flows].agg(["sum", "count"])
    interim = interim.reindex(pd.MultiIndex.from_frame(dfp[["cnpj", "fy"]]))
    for col in flows:
        complete = interim[(col, "count")].to_numpy() == 3
        dfp[col] = (dfp[col] - interim[(col, "sum")].to_numpy()).where(complete)

    quarters = pd.concat([itr, dfp], ignore_index=True)
    # depr_amort is cumulative within the fiscal year: subtract the previous quarter's, NaN if missing
    if "depr_amort" in quarters.columns:
        key = ["cnpj", "fy", "fq"]
        cum = quarters.dropna(subset=["depr_amort"]).drop_duplicates(key, keep="last")[[*key, "depr_amort"]]
        previous = quarters[key].merge(cum.assign(fq=cum["fq"] + 1), on=key, how="left")["depr_amort"]
        current = quarters[key].merge(cum, on=key, how="left")["depr_amort"]
        quarters["depr_amort"] = current - previous.where(quarters["fq"] != 1, 0.0)

    return (quarters.drop(columns=["report_type", "fy", "fq"])
                    # a quarter in both (rare restatement overlap): keep ITR
                    .sort_values(["cnpj", "reference_date"], kind="stable")
                    .drop_duplicates(["cnpj", "reference_date"], keep="first")
                    .reset_index(drop=True))
