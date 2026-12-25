"""cvm/delistings.py — delisting date, reason and registry status per ticker, from CVM's company
register (cad_cia_aberta.csv). build_dataset/terminal_events.py uses it to price delistings.

The register has one row per company ever registered and no ticker, hence the join through the
FCA crosswalk.
"""

import io
import logging

import pandas as pd

from .. import config
from ..storage import write_parquet
from . import http
from .crosswalk import CROSSWALK_PATH

log = logging.getLogger("cvm")

CAD_URL = "https://dados.cvm.gov.br/dados/CIA_ABERTA/CAD/DADOS/cad_cia_aberta.csv"
OUTPUT_PATH = config.CVM_DIR / "delist_events.parquet"


def build_delist_events() -> pd.DataFrame:
    """ticker -> cnpj, delist_date, motivo_cancel, sit, sector. sit == 'ATIVO' for a ticker that stopped
    trading means an unspliced rename, not a delisting."""
    text = http.fetch_csv_url(CAD_URL)
    if text is None:
        raise RuntimeError(f"failed to fetch CVM company registry from {CAD_URL}")
    cad = pd.read_csv(io.StringIO(text), sep=";", dtype=str)
    cad["cnpj"] = cad["CNPJ_CIA"].str.replace(r"\D", "", regex=True)
    cad["delist_date"] = pd.to_datetime(cad["DT_CANCEL"], errors="coerce")

    # One row per registration EPISODE, so a company can have several, with different statuses.
    # Keep the current one: any ATIVO row, else the latest cancellation.
    cad = (
        cad.assign(_is_ativo=cad["SIT"] == "ATIVO")
           .sort_values(["_is_ativo", "delist_date"], na_position="first")
           .drop_duplicates("cnpj", keep="last")
    )

    xwalk = pd.read_parquet(CROSSWALK_PATH)[["ticker", "cnpj"]].dropna(subset=["cnpj"])
    merged = xwalk.merge(
        cad[["cnpj", "delist_date", "MOTIVO_CANCEL", "SIT", "SETOR_ATIV"]], on="cnpj", how="inner"
    )
    out = pd.DataFrame({
        "ticker": merged["ticker"],
        "cnpj": merged["cnpj"],
        "delist_date": merged["delist_date"],
        "motivo_cancel": merged["MOTIVO_CANCEL"],
        "sit": merged["SIT"],
        "sector": merged["SETOR_ATIV"],
    })
    write_parquet(out, OUTPUT_PATH)
    log.info("delist_events: %d tickers resolved (%d with a cancellation reason) -> %s",
              len(out), out["motivo_cancel"].notna().sum(), OUTPUT_PATH)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(message)s")
    build_delist_events()
