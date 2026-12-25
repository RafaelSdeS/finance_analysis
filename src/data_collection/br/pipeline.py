"""
pipeline.py — orchestration + CLI for BR data collection.

STAGES below is the one definition of what a BR collection runs and in which order;
refresh.py reuses it. Same code runs prototype and full-scale; only the ticker list and
checkpoint dir change. Each collector is resumable via its checkpoint.

Usage (from project root):
    python -m src.data_collection.br.pipeline --mode prototype
    python -m src.data_collection.br.pipeline --mode full_scale
    python -m src.data_collection.br.pipeline --mode full_scale --dry-run
    python -m src.data_collection.br.pipeline --mode update --steps filing_dates company_info
    python -m src.data_collection.br.pipeline --mode prototype --tickers PETR4 VALE3
"""

import argparse
import logging
import sys

import pandas as pd

from . import collect_delisted, collectors, macro
from .. import config
from ..cvm import company_info as cvm_company_info
from ..cvm import filing_dates as cvm_filing_dates
from ..cvm import ratios as cvm_ratios
from ..yf import dividends as yf_dividends
from ..runlog import recorded
from ..yf import prices as yf_prices

log = logging.getLogger("pipeline")

# Market-wide tables every later stage reads. filing_dates comes first: the FCA crosswalk
# behind company_info takes cvm_code from it, and Stage 2 falls back to the statutory
# deadline (lookahead for a late filer) for any quarter it is missing.
REFERENCE_STAGES = ("filing_dates", "macro", "company_info", "corporate_events")
# delisted sits after prices (its candidates are what prices left uncollected) and before
# fundamentals (which only cover tickers with a price file).
STAGES = (*REFERENCE_STAGES, "prices", "delisted", "fundamentals", "dividends")


def _collect(name: str, tickers: list[str], mode: str):
    """Per-data-type source switch, from config.DATA_SOURCE, for every mode. Flip an entry
    to "bolsai" to opt into the paid path for that data type.

    YFINANCE_ONLY_TICKERS (e.g. BOVA11) always use yfinance.
    """
    # Split tickers: yfinance-only vs global data source
    yf_only = [t for t in tickers if t in config.YFINANCE_ONLY_TICKERS]
    others = [t for t in tickers if t not in config.YFINANCE_ONLY_TICKERS]

    fn_map = {
        ("prices", "bolsai"): collectors.collect_prices,
        ("prices", "yfinance"): yf_prices.collect_prices_yf,
        ("fundamentals", "bolsai"): collectors.collect_fundamentals,
        ("fundamentals", "cvm"): cvm_ratios.collect_fundamentals_cvm,
        ("dividends", "bolsai"): collectors.collect_dividends,
        ("dividends", "yfinance"): yf_dividends.collect_dividends_yf,
    }

    if others:
        source = config.DATA_SOURCE.get(name, "bolsai")
        fn = fn_map[(name, source)]
        fn(others, mode)

    # Collect yfinance-only tickers via yfinance
    if yf_only:
        fn = fn_map[(name, "yfinance")]
        fn(yf_only, mode)


def _active_tickers(requested: list[str] | None = None) -> list[str]:
    """status == 'ATIVO' tickers, optionally limited to `requested`."""
    if not config.COMPANY_INFO_PATH.exists():
        raise RuntimeError(f"{config.COMPANY_INFO_PATH} missing -- run --steps filing_dates company_info")
    df = pd.read_parquet(config.COMPANY_INFO_PATH)
    active = set(df.loc[df["status"] == "ATIVO", "ticker"].dropna())
    return sorted(active if requested is None else active & set(requested))


def price_universe(requested: list[str] | None = None) -> list[str]:
    """Tickers whose free yfinance series gets refreshed: ATIVO ones, everything already
    on disk, and the benchmarks.

    On-disk tickers stay in even when company_info reads non-ATIVO: CVM's status is per
    company, not per ticker, so a stock that still trades can read cancelled forever
    (AMER3, LIGT3). A ticker with no file and no ATIVO status is collect_delisted's job.

    Raises when nothing is known yet -- refreshing only the benchmark must not pass for
    a successful collection.
    """
    known = set(_active_tickers()) | {p.stem for p in config.PRICES_DIR.glob("*.parquet")}
    if requested is not None:
        known &= set(requested) | set(config.BENCHMARK_TICKERS)
    if not known - set(config.BENCHMARK_TICKERS):
        raise RuntimeError("no BR tickers to collect: none requested is ATIVO in "
                           f"{config.COMPANY_INFO_PATH} or has a price file on disk")
    return sorted(known | set(config.BENCHMARK_TICKERS))


def _collect_delisted(mode: str, requested: list[str] | None) -> None:
    """Paid BolsAI backfill of dead tickers: only on a whole-universe full_scale run."""
    if mode != "full_scale" or requested is not None:
        log.info("delisted: skipped (full_scale without --tickers only)")
    elif not config.BOLSAI_API_KEY:
        log.warning("delisted: SKIPPED, no BOLSAI_API_KEY in .env -- dead tickers not already "
                    "on disk stay missing (survivorship bias)")
    else:
        collect_delisted.collect()


def run(mode: str, tickers: list[str] | None = None, dry_run: bool = False,
        steps: tuple[str, ...] = STAGES) -> bool:
    """Run `steps` in STAGES order. `tickers=None` means the whole known universe.

    Ticker lists are resolved inside each stage, not up front: company_info may only
    exist, or only list a new ticker, once its own stage has run.
    """
    stages = {
        "filing_dates": lambda: cvm_filing_dates.collect_filing_dates(),
        "macro": lambda: macro.collect_macro(mode),
        "company_info": lambda: cvm_company_info.synthesize_company_info(),
        "corporate_events": lambda: yf_dividends.collect_splits_yf(price_universe(tickers), mode),
        "prices": lambda: _collect("prices", price_universe(tickers), mode),
        "delisted": lambda: _collect_delisted(mode, tickers),
        "fundamentals": lambda: _collect("fundamentals", _active_tickers(tickers), mode),
        "dividends": lambda: _collect("dividends", _active_tickers(tickers), mode),
    }
    names = [s for s in STAGES if s in steps]
    log.info("BR COLLECTION | mode=%s | tickers=%s | stages: %s | sources: %s", mode,
             "all known" if tickers is None else len(tickers), ", ".join(names), config.DATA_SOURCE)
    if "bolsai" in config.DATA_SOURCE.values() and not config.BOLSAI_API_KEY:
        log.warning("BOLSAI_API_KEY not set (add it to .env) -- data types routed to bolsai will fail")
    if dry_run:
        try:
            universe = price_universe(tickers)
            log.info("DRY RUN | %d tickers known now: %s ...", len(universe), universe[:20])
        except RuntimeError as e:
            log.info("DRY RUN | nothing on disk yet, company_info would supply the list (%s)", e)
        return True

    for name in names:
        log.info("--- stage: %s ---", name)
        try:
            stages[name]()
        except Exception as e:
            log.error("stage %s failed: %s", name, e, exc_info=True)
            return False

    log.info("DONE. Next: python -m src.build_dataset.build_ml_dataset")
    return True


def main():
    p = argparse.ArgumentParser(description="BR data collection pipeline")
    p.add_argument("--mode", choices=["prototype", "full_scale", "update"], default="prototype")
    p.add_argument("--tickers", nargs="+", help="override ticker list")
    p.add_argument("--steps", nargs="+", choices=STAGES, default=STAGES,
                   help="which stages to run (order is fixed; default: all)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    config.setup_logging("collection")
    tickers = [t.upper() for t in args.tickers] if args.tickers else None
    if tickers is None and args.mode == "prototype":
        tickers = config.PROTOTYPE_TICKERS
    if args.dry_run:
        run(args.mode, tickers, dry_run=True, steps=args.steps)
        return
    with recorded(config.BR_RAW_DIR, command="br.pipeline", mode=args.mode, stages=args.steps,
                  tickers=tickers) as entry:
        entry["ok"] = run(args.mode, tickers, steps=args.steps)
    sys.exit(0 if entry["ok"] else 1)


if __name__ == "__main__":
    main()
