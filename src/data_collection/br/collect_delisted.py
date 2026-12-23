"""
collect_delisted.py — BolsAI price backfill for delisted or never-collected tickers.

pipeline.py's collectors start from active tickers, so delisted names need this: it goes through
BolsAI's full ticker list. Suffix-11 codes may be companies (SULA11) or funds (HGLG11), so they
are included only when the FCA crosswalk confirms a CVM-registered company.

Usage (from project root):
    python -m src.data_collection.br.collect_delisted --dry-run
    python -m src.data_collection.br.collect_delisted
    python -m src.data_collection.br.collect_delisted --tickers SMLS3 LAME4 HGTX3
"""

import argparse
import json
import re

from . import collectors
from .. import config

_STOCK = re.compile(r"^[A-Z0-9]{4}[3-8]$")
_UNIT = re.compile(r"^[A-Z]{4}11$")         # units (SULA11); funds excluded via crosswalk


def _known_renamed_tickers() -> set[str]:
    """Old codes of renames/mergers in ticker_continuity.json. BolsAI serves the successor's
    current data under a retired code, so collecting one would duplicate the company's history.
    find_rename_candidates() (Stage 2) reports renames not in the map yet."""
    events = json.loads(config.CONTINUITY_PATH.read_text())["events"]
    return {e["old"] for e in events if e["type"] in ("rename", "merger")}


def candidate_tickers(all_tickers, existing, crosswalk_tickers=None) -> list[str]:
    """Stock-like tickers with no price file yet: suffixes 3-8, and 11 when the crosswalk
    confirms a company. Known renamed codes are excluded."""
    cands = {t for t in all_tickers if _STOCK.match(t)}
    if crosswalk_tickers:
        cands |= {t for t in all_tickers if _UNIT.match(t) and t in crosswalk_tickers}
    return sorted(cands - set(existing) - set(config.BENCHMARK_TICKERS) - _known_renamed_tickers())


def collect(tickers: list[str] | None = None, dry_run: bool = False) -> None:
    """Backfill prices for `tickers`, or for every candidate BolsAI knows that isn't on disk."""
    if tickers:
        cands = [t.upper() for t in tickers]
    else:
        existing = {f.stem for f in config.PRICES_DIR.glob("*.parquet")}
        crosswalk = set()
        xwalk_path = config.CVM_DIR / "fca_crosswalk.parquet"
        if xwalk_path.exists():
            import pandas as pd
            crosswalk = set(pd.read_parquet(xwalk_path)["ticker"])
        else:
            print("note: no FCA crosswalk on disk — suffix-11 units skipped "
                  "(run br.pipeline --steps company_info first to include them)")
        cands = candidate_tickers(collectors.get_all_tickers_raw(), existing, crosswalk)

    print(f"{len(cands)} candidate tickers")
    if dry_run:
        print(" ".join(cands))
        return

    # One call for the whole list: collect_prices() holds its own checkpoint, and parallel calls
    # would overwrite each other's.
    collectors.collect_prices(cands, "full_scale")


def main():
    p = argparse.ArgumentParser(description="Backfill prices for delisted tickers")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--tickers", nargs="+", help="override candidate list")
    args = p.parse_args()
    collect(args.tickers, args.dry_run)


if __name__ == "__main__":
    main()
