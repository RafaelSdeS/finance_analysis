"""refresh.py — one-command top-up for BR + US: macro, dividends, prices, fundamentals.

Dividends come from the same yfinance response as prices, in two passes: a tail-only fetch for
every ticker, then a full refetch only for tickers with a new dividend or split, whose stored
adj_close is stale. `--full` refetches everyone in full. `--only dividends` has no price fetch
to share, so it runs the standalone collector.

BR's "macro" stage runs every market-wide table (br/pipeline.py's REFERENCE_STAGES).

Usage (from project root):
    python -m src.data_collection.refresh                    # both markets, all stages
    python -m src.data_collection.refresh --market us
    python -m src.data_collection.refresh --only macro prices
    python -m src.data_collection.refresh --full
    python -m src.data_collection.refresh --workers 12

    # keep a laptop awake during long runs (resumable per ticker if it dies anyway)
    systemd-inhibit --what=sleep:idle python -m src.data_collection.refresh
"""

import argparse
import logging
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import checkpoint, config
from .br import pipeline as br_pipeline
from .sec import crosswalk, fundamentals as sec_fundamentals, universe as sec_universe
from .us.fred_collectors import collect_macro_us
from .yf.dividends import collect_dividends_yf
from .yf.prices import collect_prices_yf

log = logging.getLogger("refresh")

# Each thread paces itself, so the request rate grows with workers. 8 triggered Yahoo 429s.
DEFAULT_WORKERS = 4
US_MODE = "us_full_scale_v2"  # shares us/pipeline.py's checkpoints
ALL_STAGES = ["macro", "dividends", "prices", "fundamentals"]

# How far back to look for new filings when there is no checkpoint yet.
FUNDAMENTALS_LOOKBACK_DAYS = 90


def _us_tickers() -> list[str]:
    return sorted(p.stem for p in config.US_PRICES_DIR.glob("*.parquet"))


def _refresh_us_fundamentals(all_priced: list[str]) -> None:
    """Rebuild only companies with a new 10-K/10-Q since the last refresh. After a parser fix,
    run collect_fundamentals_us instead, which rebuilds everyone.

    `--workers` isn't passed on: it is tuned for Yahoo, while SEC's limit is enforced by the
    lock in sec/http.py.
    """
    cp = checkpoint.load("us_fundamentals_delta", "refresh")
    since = cp.get("last_run")
    since = pd.Timestamp(since) if since else pd.Timestamp.now() - timedelta(days=FUNDAMENTALS_LOOKBACK_DAYS)

    filings = sec_universe.build_filings(progress=False)
    cw = pd.read_parquet(crosswalk.CROSSWALK_PATH) if crosswalk.CROSSWALK_PATH.exists() \
        else crosswalk.build_crosswalk_tier1()
    priced = set(all_priced)
    new_ciks = set(filings.loc[filings["date_filed"] > since, "cik"])
    delta = sorted(t for t, cik in zip(cw["ticker"], cw["cik"]) if cik in new_ciks and t in priced)

    if not delta:
        log.info("fundamentals us: no new filings since %s", since.date())
        return
    log.info("fundamentals us: %d ticker(s) with filings since %s", len(delta), since.date())
    sec_fundamentals.collect_fundamentals_us(delta)

    checkpoint.save("us_fundamentals_delta", "refresh",
                     {"last_run": datetime.now(timezone.utc).isoformat()})


def _refresh_prices_and_dividends(tickers: list[str], mode: str, stages: set[str], full: bool,
                                   workers: int, **price_kwargs) -> None:
    """The prices+dividends pass for either market (see module docstring). `price_kwargs` goes
    straight to collect_prices_yf."""
    if "prices" not in stages:
        if "dividends" in stages:
            log.info("--- dividends (%d tickers) ---", len(tickers))
            dividend_dir = price_kwargs.get("dividend_dir")
            suffix = price_kwargs.get("suffix")
            floor = price_kwargs.get("floor")
            collect_dividends_yf(tickers, mode, dividend_dir=dividend_dir, suffix=suffix,
                                  floor=floor, workers=workers)
        return

    want_dividends = "dividends" in stages
    log.info("--- prices%s (%d tickers) ---", " + dividends" if want_dividends else "", len(tickers))
    if full:
        collect_prices_yf(tickers, mode, workers=workers, collect_dividends=want_dividends,
                           **price_kwargs)
        return

    changed = collect_prices_yf(tickers, mode, workers=workers, full_refetch=set(),
                                 collect_dividends=want_dividends, **price_kwargs) or set()
    if changed:
        log.info("--- prices full re-fetch for %d changed ticker(s) ---", len(changed))
        collect_prices_yf(sorted(changed), mode, workers=workers, full_refetch=changed,
                           collect_dividends=want_dividends, **price_kwargs)


def _run_br(steps: tuple[str, ...]) -> None:
    if not br_pipeline.run("update", steps=steps):
        raise SystemExit("BR refresh aborted: a stage failed, see the log above")


def _refresh_br(stages: set[str], full: bool, workers: int) -> None:
    if "macro" in stages:
        _run_br(br_pipeline.REFERENCE_STAGES)

    if stages & {"prices", "dividends"}:
        _refresh_prices_and_dividends(br_pipeline.price_universe(), "update", stages, full, workers)

    if "fundamentals" in stages:
        _run_br(("fundamentals",))


def _refresh_us(stages: set[str], full: bool, workers: int) -> None:
    tickers = _us_tickers()
    if "macro" in stages:
        log.info("--- US macro ---")
        collect_macro_us(US_MODE)

    _refresh_prices_and_dividends(tickers, US_MODE, stages, full, workers,
                                   price_dir=config.US_PRICES_DIR, dividend_dir=config.US_DIVIDENDS_DIR,
                                   suffix="", floor="1900-01-01")

    if "fundamentals" in stages:
        log.info("--- US fundamentals (delta) ---")
        _refresh_us_fundamentals(tickers)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--market", choices=["br", "us", "both"], default="both")
    p.add_argument("--only", nargs="+", choices=ALL_STAGES, default=ALL_STAGES,
                    help="stages to run (order is always macro, then prices+dividends folded "
                         "into one pass, then fundamentals)")
    p.add_argument("--full", action="store_true",
                    help="full-span price re-fetch for every ticker, not just ones with a new "
                         "dividend/split since last run (slow; the old always-on behavior)")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = p.parse_args()

    config.setup_logging("refresh")
    stages = set(args.only)

    if args.market in ("br", "both"):
        log.info("=" * 60)
        log.info("REFRESH: BR")
        log.info("=" * 60)
        _refresh_br(stages, args.full, args.workers)

    if args.market in ("us", "both"):
        log.info("=" * 60)
        log.info("REFRESH: US")
        log.info("=" * 60)
        _refresh_us(stages, args.full, args.workers)

    log.info("DONE.")


if __name__ == "__main__":
    main()
