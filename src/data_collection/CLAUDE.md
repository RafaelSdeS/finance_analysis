# Stage 1: data collection

`br/`, `us/` = orchestration per market. `cvm/`, `sec/`, `yf/` = one package per source. Shared helpers sit at the
package root. Vendor details (endpoints, limits, known errors): `docs/DATA_VENDORS_OVERVIEW.md`.

## BR

`br/pipeline.py` is the only definition of what a BR collection runs, in this order; `refresh.py` reuses it:

`filing_dates → macro → company_info → sectors → corporate_events → prices → delisted → fundamentals → dividends`

- `filing_dates` must be fresh. A quarter without a real filing date falls back to the legal deadline, which is
  lookahead for a late filer.
- **Price universe:** ATIVO tickers, everything already on disk, and the benchmarks. CVM's status is per company, not per
  ticker, so a stock that still trades can read cancelled forever.
- `--mode full_scale` rebuilds fundamentals for every ticker in the CVM crosswalk, delisted ones included. `update`
  and `prototype` cover ATIVO tickers only.
- `delisted` is the only paid step. It needs a BolsAI key and a `full_scale` run without `--tickers`; otherwise it logs
  that it was skipped. BolsAI can serve a live successor's prices under a dead code, so check the new tickers.
- `config.DATA_SOURCE` picks the source per data type: yfinance for prices and dividends, CVM for fundamentals.

| Module | Purpose |
|---|---|
| `config.py` | paths, tickers, series ids, `DATA_SOURCE`, `setup_logging()` |
| `checkpoint.py`, `storage.py` | resume state and skip list; idempotent merge-validate-write |
| `validate.py` | schema and range gates, called at write time |
| `ratios.py` | `compute_ratios()` and `FUND_FULL_COLS`, shared by every fundamentals source |
| `br/collect_delisted.py`, `br/collectors.py` | dead tickers' prices; the BolsAI collectors |
| `br/macro.py`, `us/fred_collectors.py` | BCB and FRED macro series |
| `cvm/` | filing dates, crosswalk, statements, shares, ratios, company info, delistings |
| `sec/` | US filer roster, ticker-CIK crosswalk and four fundamentals tiers, combined in `fundamentals.py` |

## BR source gotchas

- **Never use yfinance for BR fundamentals.** Levels are wrong, and for VALE3 and PETR4 it serves the ADR's dollar figures
  labelled as BRL.
- CVM flows are converted to trailing 12 months for every ticker.
- CVM's crosswalk has no ticker codes before 2018 and lists codes as of each filing, so a renamed ticker vanishes from
  later years. Rescanning years will not find it.
- CVM's company registry has duplicate rows per CNPJ. Keep the active or latest one, don't just deduplicate.
- CVM share counts: later forms restate an old date's count for splits that came after it. `shares.py` keeps the first one
  filed, and `ratios._apply_share_events` applies the splits. Share counts are still wrong around many splits (see the
  failing `test_instrument_basis.py`).
- A non-ATIVO ticker only returns to ATIVO if its own prices traded in the last 120 days.
- BCB series: SELIC is 11, not 432 (the annual target). SELIC and CDI are daily percentages, IPCA is monthly.
- Quarantined tickers and the reason for each: `quality_filters.QUARANTINED_TICKERS`.

## yfinance gotchas

- A new dividend or split rewrites all earlier `adj_close`, so that ticker needs a full refetch, not a tail.
- Yahoo's prices **and volume** come split-adjusted. `close`, `volume` and `traded_amount` are stored as traded at the time;
  only `adj_*` and `volume_adjusted` are on today's basis.
- An empty response without an exception is retried. It does not prove there is no coverage.
- Today's bar is dropped while the market is open. OHLC values outside the low-high bracket are repaired.
- More than 4 workers triggered HTTP 429.

## US (SEC) gotchas

- Fundamentals tiers by period: `fds.py` (1995-2000, EX-27), `selected_financial_data.py` (annual, 2001-2006),
  `tenq.py` (Q1-Q3 of the same window) and `companyfacts.py` (XBRL, 2009 on). Design: `docs/US_COLLECTOR_ARCHITECTURE.md`.
- Only USD facts are accepted. Foreign filers reporting in another currency get NaN.
- The ticker crosswalk lists current companies only, so the US panel is survivor-only. `sec/universe.py` measures the gap
  and the manifest records it as `survivorship_coverage`.
- `CIK_OVERRIDES` fixes tickers that SEC maps to the wrong company.
- Set `SEC_USER_AGENT` in `.env`: SEC asks every client to identify itself.
