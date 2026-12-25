"""pipeline.py — orchestration + CLI for US data collection, in the shape of br/pipeline.py.

Prices and dividends resume from the checkpoints of `--mode` (default us_full_scale_v2); pass
another mode for a throwaway run. Fundamentals rebuilds every priced ticker each time, so parser
fixes reach companies already collected.

RESUME=1 skips tickers whose prices or fundamentals file exists. Only for resuming an interrupted
first backfill within hours: normal price runs refetch the whole span on purpose, or later
dividends would never adjust stored history.

Usage (from project root):
    python -m src.data_collection.us.pipeline
    python -m src.data_collection.us.pipeline --steps prices dividends
    python -m src.data_collection.us.pipeline --tickers AAPL MSFT --dry-run
    RESUME=1 python -m src.data_collection.us.pipeline --steps prices fundamentals
"""

import argparse
import logging
import os
import sys

import pandas as pd

from .. import config
from ..runlog import recorded
from ..sec import company_info, crosswalk, fundamentals, universe
from ..yf.dividends import collect_dividends_yf
from ..yf.prices import collect_prices_yf
from .fred_collectors import collect_macro_us

log = logging.getLogger("us.pipeline")
MODE = "us_full_scale_v2"


def _all_tickers() -> list[str]:
    cw = pd.read_parquet(crosswalk.CROSSWALK_PATH) if crosswalk.CROSSWALK_PATH.exists() \
        else crosswalk.build_crosswalk_tier1()
    return cw["ticker"].tolist()


def run_universe():
    filings = universe.build_filings()
    universe.build_roster(filings)


def run_macro(mode: str = MODE):
    collect_macro_us(mode)


def run_prices(tickers: list[str] | None = None, mode: str = MODE):
    # 8 workers triggered Yahoo 429s
    collect_prices_yf(tickers or _all_tickers(), mode=mode, price_dir=config.US_PRICES_DIR,
                       suffix="", floor="1900-01-01", skip_existing=os.environ.get("RESUME") == "1",
                       workers=4)


def run_dividends(tickers: list[str] | None = None, mode: str = MODE):
    collect_dividends_yf(tickers or _all_tickers(), mode=mode, dividend_dir=config.US_DIVIDENDS_DIR,
                          suffix="", floor="1900-01-01")


def run_fundamentals(tickers: list[str] | None = None):
    t = tickers or sorted(p.stem for p in config.US_PRICES_DIR.glob("*.parquet"))
    fundamentals.collect_fundamentals_us(t, skip_existing=os.environ.get("RESUME") == "1")


def run_company_info(tickers: list[str] | None = None):
    company_info.collect_company_info(tickers or _all_tickers())


# In dependency order: fundamentals reads which tickers have prices on disk.
STEPS = {"universe": run_universe, "macro": run_macro, "prices": run_prices,
         "dividends": run_dividends, "fundamentals": run_fundamentals,
         "company_info": run_company_info}

# Steps differ in what they take: (tickers, mode), (tickers,) or nothing.
_TICKERS_AND_MODE = {"prices", "dividends"}
_TICKERS_ONLY = {"fundamentals", "company_info"}
_MODE_ONLY = {"macro"}


def run(steps: list[str], tickers: list[str] | None, mode: str, dry_run: bool = False) -> bool:
    if dry_run:
        log.info("DRY RUN | mode=%s | steps=%s", mode, steps)
        if tickers:
            log.info("tickers (override): %d -> %s", len(tickers),
                      tickers[:20] + (["..."] if len(tickers) > 20 else []))
        return True

    for step in steps:
        log.info("=== us.pipeline: %s ===", step)
        fn = STEPS[step]
        try:
            if step in _TICKERS_AND_MODE:
                fn(tickers, mode)
            elif step in _TICKERS_ONLY:
                fn(tickers)
            elif step in _MODE_ONLY:
                fn(mode)
            else:
                fn()
        except Exception as e:
            log.error("step %s failed: %s", step, e, exc_info=True)
            return False
    return True


def main():
    p = argparse.ArgumentParser(description="US-equities staged data collection pipeline")
    p.add_argument("--mode", default=MODE, help="checkpoint namespace (default: %(default)s)")
    p.add_argument("--tickers", nargs="+", help="override ticker universe for prices/dividends/"
                   "fundamentals/company_info (default: SEC crosswalk, or on-disk priced set "
                   "for fundamentals)")
    p.add_argument("--steps", nargs="+", choices=list(STEPS),
                    help="which steps to run, in order (default: all six)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    config.setup_logging("us-collection")
    steps = args.steps or list(STEPS)
    tickers = [t.upper() for t in args.tickers] if args.tickers else None

    if args.dry_run:
        run(steps, tickers, args.mode, dry_run=True)
        return
    with recorded(config.US_RAW_DIR, command="us.pipeline", mode=args.mode, stages=steps,
                  tickers=tickers) as entry:
        entry["ok"] = run(steps, tickers, args.mode)
    sys.exit(0 if entry["ok"] else 1)


if __name__ == "__main__":
    main()
