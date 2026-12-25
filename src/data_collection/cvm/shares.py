"""cvm/shares.py — FRE capital_social -> shares-outstanding timeline per cnpj."""

import logging

import pandas as pd

from .. import config
from ..storage import write_parquet
from . import http

log = logging.getLogger("cvm")

SHARES_PATH = config.CVM_DIR / "shares.parquet"
_FRE_COLS = ["cnpj", "effective_date", "shares"]


def _parse_year(zf, year: int) -> pd.DataFrame:
    rows = []
    for r in http.read_csv(zf, f"fre_cia_aberta_capital_social_{year}.csv"):
        if r.get("Tipo_Capital") != "Capital Integralizado":
            continue
        try:
            shares = int(r.get("Quantidade_Total_Acoes", "") or 0)
        except ValueError:
            continue
        if shares <= 0:
            continue
        rows.append({
            "cnpj": http.digits(r.get("CNPJ_Companhia")),
            "effective_date": r.get("Data_Autorizacao_Aprovacao") or r.get("Data_Referencia"),
            "shares": shares,
        })
    return pd.DataFrame(rows, columns=_FRE_COLS)


def collect_shares() -> pd.DataFrame:
    """Per-cnpj timeline of total shares: (cnpj, effective_date, shares)."""
    frames = [pd.read_parquet(p) for p in http.refresh_years("FRE", "fre", _parse_year)]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=_FRE_COLS)
    df["effective_date"] = pd.to_datetime(df["effective_date"], errors="coerce")
    # Later forms restate an old approval date's count for splits that came after it. Keep the
    # first one filed: ratios._apply_share_events applies those splits itself. The sort must be
    # stable, or which one survives is arbitrary.
    df = (df.dropna(subset=["effective_date"])
            .sort_values("effective_date", kind="stable")
            .drop_duplicates(["cnpj", "effective_date"], keep="first")
            .reset_index(drop=True))
    write_parquet(df, SHARES_PATH)
    log.info("shares: %d rows, %d companies -> %s", len(df), df["cnpj"].nunique(), SHARES_PATH)
    return df
