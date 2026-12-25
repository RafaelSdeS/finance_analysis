# US Collector Architecture: How It Works

Reference guide, not a plan or audit — a walkthrough of what the US collection code
actually does today and why it's shaped the way it is. For the buildout history, open
items, and measured bug list, see `archive/US_EQUITIES_EXPANSION_PLAN.md` (the live log this
doc summarizes the *end state* of) and `archive/US_COLLECTOR_FIX_PLAN.md`. For per-vendor
mechanics (auth, rate limits, endpoints) shared with BR, see `DATA_VENDORS_OVERVIEW.md`.
This doc only covers Stage 1 (collection) plus the handful of Stage 2 functions that
are genuinely US-specific (`build_us_dataset.py`).

## Why the US side is structured differently from BR

BR's fundamentals come from one API (CVM open data, with BolsAI as an opt-in
alternative) that already normalizes to one schema. The US has no equivalent —
`SEC EDGAR` publishes raw filings in three incompatible formats across its history
(tag-value EX-27 exhibits pre-2001, plain HTML tables 2001-2006, structured XBRL
2007+), and a company's *ticker* is not a stable historical key at all (SEC clears a
dead company's ticker field once it stops filing). Two structural choices follow from
that, and both are what make this side of the codebase worth understanding on its own
terms:

1. **CIK, not ticker, is the real join key.** Every fundamentals tier is built
   `per-CIK`, then mapped back to a ticker only via a crosswalk. This is also why the
   codebase can *measure* survivorship bias instead of just acknowledging it in prose
   (see `sec/universe.py` below) — something the BR side has no equivalent for.
2. **Fundamentals collection is a 4-tier waterfall, not one vendor call.** Each tier
   covers a different era, has a different failure mode, and gets combined
   deterministically (`sec/fundamentals.py`) rather than picked once per company.

## Orchestration: `src/data_collection/us/pipeline.py`

Same shape as `br/pipeline.py`: one CLI (`python -m src.data_collection.us.pipeline`)
dispatching to six independent `run_*` stage functions via `--steps`:

| Step | Function | Ticker-independent? |
|---|---|---|
| `universe` | `run_universe` → `sec.universe.build_filings/build_roster` | yes |
| `macro` | `run_macro` → `fred_collectors.collect_macro_us` | yes |
| `prices` | `run_prices` → `yf.prices.collect_prices_yf` | no |
| `dividends` | `run_dividends` → `yf.dividends.collect_dividends_yf` | no |
| `fundamentals` | `run_fundamentals` → `sec.fundamentals.collect_fundamentals_us` | no |
| `company_info` | `run_company_info` → `sec.company_info.collect_company_info` | no |

Dependency order matters once: `fundamentals` has no ticker list of its own — by
default it reads back whatever `prices` already wrote to `US_PRICES_DIR` (`run_fundamentals`'s
default is `sorted(p.stem for p in config.US_PRICES_DIR.glob("*.parquet"))`), so
prices must run first in a fresh build. `universe`/`macro` don't depend on a ticker
list at all.

**Two independent resume mechanisms, don't confuse them:**
- `--mode` picks the *checkpoint namespace* for prices/dividends (default
  `"us_full_scale_v2"`). Passing a different value runs under a throwaway namespace
  without touching the real run's saved progress — useful for a one-off smoke test.
- `RESUME=1` (an env var, not a flag) makes prices/fundamentals `skip_existing`: skip a
  ticker outright if its output parquet already exists. This is *narrower* than it
  sounds:
  - For **fundamentals**, the normal (non-resume) behavior is a full rebuild of every
    already-priced ticker — deliberate, because a derivation fix (e.g. the Q4-backfill
    logic, or a new `CONCEPT_MAP` entry) must reach every company already on disk, not
    just new ones. `RESUME=1` is for resuming after a crash with *no* derivation change
    since, or for running fundamentals concurrently with a separate `prices` run (they
    hit different services — yfinance vs. SEC EDGAR — so no rate-limit conflict).
  - For **prices**, a normal run always re-fetches a ticker's *entire* span on purpose
    (a dividend paid after the last collection needs the whole `adj_close` history
    revisited). `RESUME=1` is only safe for resuming an interrupted first-time backfill
    within the same short window — never for resuming a backfill that spans weeks,
    which is exactly the staleness bug the full re-fetch design exists to prevent.

## Universe & crosswalk: two deliberately separate concepts

This is the part of the US pipeline with no BR analogue at all, and it's worth
understanding as two *different* datasets answering two *different* questions:

### `sec/crosswalk.py` — "what ticker does this CIK trade under **today**?"

`build_crosswalk_tier1()` fetches SEC's `company_tickers.json` — current listings
only. This is what `pipeline.py`'s `_all_tickers()`, `fundamentals.py`, and
`company_info.py` all key off of to resolve a ticker to a CIK. It is **survivor-only
by construction**: SEC clears the ticker field the moment a company stops filing, so
Enron/Lehman/Twitter all resolve to `tickers: []` here. `CIK_OVERRIDES` patches two
confirmed cases (XOM, BLK) where SEC's own JSON points a ticker at a near-empty
*shell* CIK created for a corporate restructuring, while the real multi-decade filing
history sits under a different, older CIK — a data-quality fix at the crosswalk layer
that would otherwise silently misattribute those two companies' entire history.

### `sec/universe.py` — "which companies were **actually filing** in year Y?"

`build_filings()` walks EDGAR's `full-index/{year}/QTR{q}/master.idx` back to 1994Q1,
keeping every 10-K/10-Q-family filing (regex `^10-K|^10-Q`, explicitly excluding
`NT 10-K`/`NT 10-Q` late-filing notices). `build_roster()` collapses that into
`(cik, year)` — one row per company per year it filed. Because this is built from
*what was actually filed*, not from a current-day company list, Enron/Lehman/WorldCom/
Twitter all show up here — this is the genuinely survivorship-bias-free view the
crosswalk cannot provide.

`compute_coverage()` joins the two: per year, what fraction of the roster resolves to
a ticker (crosswalk) *and* has a price file on disk. This is reported in the built
dataset's manifest as `survivorship_coverage` — a measured lower bound, not a final
number, since a tier-1-only crosswalk can't recover a dead company's ticker at all
(that needs the unimplemented tiers 2-4: XBRL `dei:TradingSymbol`, pre-2009 cover-page
text, `submissions.json` `formerNames`).

Quarter caching (`fetch_quarter`) treats a closed quarter as immutable *except* within
a `QUARTER_GRACE_DAYS=10` window after it closes — a quarter that just rolled over can
still hold a partial in-progress snapshot from when it was "current."

## Prices, dividends, macro, company info

- **Prices/dividends**: pure `yfinance`, no BolsAI counterpart on the US side (that
  vendor doesn't cover US equities at all) — same `yf/prices.py`/`yf/dividends.py`
  collectors BR's `--mode update` uses. No exchange suffix needed.
- **Macro**: `fred_collectors.py` pulls each series in `config.FRED_SERIES` (14 series
  — fed funds, Treasury curve, CPI SA/NSA, PPI, unemployment, real GDP, industrial
  production, term spread, VIX, dollar index, M2, 3-month T-bill) from FRED's keyless
  `fredgraph.csv` endpoint, one full-history fetch per series per run (cheap — ~1-2K
  rows). No date-chunking needed, unlike BCB. `DTB3` (3-month T-bill, daily) is the one
  that matters most downstream: it's the US analogue of BR's `selic` and is what
  `merge_macro_us` needs at *daily* frequency for `selic_trend_20d`'s 20-row shift to
  mean the same thing as BR's — `FEDFUNDS` (monthly) would silently turn that into a
  20-*month* diff instead.
- **Company info**: `sec/company_info.py` resolves ticker → CIK (tier-1 crosswalk) →
  `submissions.json`'s `sic`/`sicDescription` — the free US analogue of BR's
  CVM-sourced sector/status. Static, current-day metadata, same point-in-time caveat
  CLAUDE.md already documents for BR's `status`/`sector` field. Unlike fundamentals
  (one output file per ticker), this writes one combined parquet, checkpointed by
  re-flushing every `flush_every=500` tickers.

## Fundamentals: the four-tier waterfall

This is the real substance of the US collector. Four independent parsers, each
covering a different SEC filing era, combined per-CIK in `sec/fundamentals.py`'s
`build_company_fundamentals()`.

```
1995 ────────── 2000 │ 2001 ────────────── 2006 │ 2007/2009 ──────────── present
   EX-27 (fds.py)     │  Item 6 (annual)          │   XBRL (companyfacts.py)
   "usably 1995-2000" │  10-Q inline HTML          │   2007+ (2009+ for
                       │  (quarterly, Q1-Q3)        │   dei:shares tags)
                       │  selected_financial_data.py│
                       │  + tenq.py                 │
```

### Tier 1 — XBRL (`sec/companyfacts.py`), 2007/2009+

Pulls `data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json` — every XBRL-tagged fact SEC
has for a company, each carrying its own `filed` date. The core discipline enforced
here: **take `min(filed)` per `(concept, start, end)`** — the value nobody could have
seen before that specific filing — never the latest restatement. Confirmed on AAPL's
FY2008 `NetIncomeLoss`: first filed at $4.834B, restated to $6.119B a filing later;
`as_first_reported()` keeps the $4.834B value stamped with its real filing date.

Real complications this tier handles, each backed by a confirmed live case:

- **Tag heterogeneity** (`CONCEPT_MAP`): revenue alone appears as `Revenues`,
  `SalesRevenueNet`, `RevenueFromContractWithCustomerExcludingAssessedTax`, etc.,
  depending on filer and era. `_resolve_item()` unions every concept's coverage
  *per period*, not "first concept present wins for the whole company" — AAPL's own
  revenue tag moved through three different concepts across its history, and picking
  one company-wide would silently lose two-thirds of the available data.
- **IFRS support**: foreign private issuers filing 20-F use a separate `ifrs-full`
  taxonomy (`Revenue`, `Equity`, `ProfitLoss`, ...) — `CONCEPT_MAP` includes both,
  and `_quarterly_only`/`_annual_only` exempt `ifrs-full` rows from the
  quarterly-duration filter entirely (foreign issuers don't file a 10-Q equivalent, so
  every one of their duration facts is ~365 days).
- **Duration collision**: XBRL tags the same fiscal `end` with quarterly, half-year,
  9-month, *and* annual durations simultaneously (a 10-Q's current-quarter + YTD
  comparatives). `_quarterly_only` keeps only 60-100 day durations; `_annual_only`
  keeps 300-380 day durations for deriving a missing Q4 separately.
- **Missing Q4** (`_derive_q4`): most 10-K filers never tag a discrete ~90-day Q4 —
  only the full fiscal year. `_derive_q4` fills it as `FY total − (Q1+Q2+Q3)`, but
  only when exactly 3 quarters nest safely inside the FY window; otherwise left NaN.
- **`shares_outstanding` scale corruption**: at least 27 real tickers have XBRL facts
  inflated 800x–1,000,000x (e.g. BTI's FY2019 reading 2.46 quadrillion instead of
  ~2.46 billion) — a wrong-units-key artifact in SEC's own data.
  `reject_sequential_outliers()` seeds a "majority magnitude cluster" (grouped by
  rounded `log10`) and walks forward *and* backward from that seed, so it correctly
  handles an isolated bad quarter (BTI-shaped), a persistent bad run following good
  history (LTM-shaped), *and* a persistent bad run at the *start* of history (CCI/TFC,
  whose very first XBRL-era values are the corrupted ones — a naive forward-only walk
  anchored on those would reject the ~67 *good* quarters that follow instead).
- **Period-end clustering** (`cluster_period_ends`): different concepts for the same
  quarter carry slightly different `end` dates (Coca-Cola's `NetIncomeLoss` tags Q2
  2008 as ending `2008-06-27`, `StockholdersEquity` tags it `2008-06-28`). Exact-date
  merging fragmented one real quarter into several near-empty rows; tolerance-based
  clustering (10-day window) fixed it.

`fundamentals_available_date` is the **max** across every populated item's own
`_filed` date on that row — the conservative choice: no single item is ever exposed
before it was genuinely public, even though a balance-sheet item can become known
before an income-statement item for the same quarter.

### Tier 2 — EX-27 (`sec/fds.py`), usably 1995-2000

EX-27 "Financial Data Schedules" were structured tag-value exhibits SEC required
before XBRL existed, eliminated in 2001. Measured real prevalence (224-filing random
sample): 1994 only 10.7% (an adoption year), 1995-2000 ranges 64-82%, 2001 is 0%. Only
**Article 5** (commercial/industrial — 83% of EX-27-bearing filings) is mapped;
Articles 6/7/9/UT (investment companies/insurance/banks/utilities) use an incompatible
tag vocabulary and are flagged via `fds_article` rather than misparsed.

The hard part of this tier is the `<MULTIPLIER>` tag (values are reported in
thousands/millions and need rescaling), which is genuinely optional per SEC's own
schema and, worse, not uniformly applied even within one company's own history
(confirmed on GAP/GIS: only 1-2 of ~20 exhibits declare it explicitly, and *not every*
undeclared exhibit needs the same rescale — some were already near-full-dollar scale).
Two escalating recovery passes:

1. `_fill_missing_multipliers()`: borrow this CIK's own canonical multiplier from a
   sibling exhibit that *did* declare it — but only accept the borrowed rescale if it
   lands the exhibit's `total_assets` closer (in log-scale) to this CIK's own explicit-
   tier median than leaving it unscaled would.
2. `infer_multiplier_from_trusted_tiers()`: for CIKs with *no* explicit multiplier
   anywhere in their own EX-27 history (confirmed on AEO/ATNI/AUSI/13 others — every
   exhibit silently stuck at the untouched default of 1.0), try each of EX-27's three
   valid multiplier values against the temporally nearest `total_assets` from the
   CIK's *other, more reliable tiers* (XBRL/tenq/item6), accepting only a match within
   3x — a real guard against confidently landing on a wrong answer from a stale or
   unrelated reference.

10-Q EX-27 exhibits report cumulative year-to-date figures (3-MOS/6-MOS/9-MOS), turned
into discrete ~3-month figures by `companyfacts.ytd_to_discrete` (shared with the tenq
tier) before ratios are recomputed.

### Tier 3 — "Item 6" gap tier (`sec/selected_financial_data.py`), 2001-2006, annual only

Every 10-K was required (Reg S-K Item 301) to carry a standardized 5-year "Selected
Financial Data" summary table until SEC eliminated the requirement in 2021. This
module scrapes that table to close the gap between EX-27 (ends ~2000) and XBRL (starts
~2007). Because consecutive filings' 5-year tables overlap by ~4 years, chaining them
gives free cross-validation.

The genuinely hard part is **finding and correctly scaling the table**, not extracting
values from it once found — `pandas.read_html` can return 342 tables from a single
filing (Intel 2010). `find_selected_financial_data_table()` scores every candidate by
year-count-in-header first, keyword-hit count second, row count last (year count must
win first — confirmed on Zion Bancorp, where a 3-year MD&A segment table with better
keyword coverage would otherwise beat the real 5-year company-wide table). Getting the
governing units caption ("in millions"/"thousands of dollars") right required several
rounds of fixes for real filings that don't state it in an obvious place: XOM's caption
omits the word "in" entirely; KMB's has an HTML `&nbsp;` inside the section heading
that broke a whitespace-only regex; ATR's real caption sits between the Item 6 heading
and the table, outnumbered 9-to-1 by unrelated captions elsewhere in the same combined
submission if the whole document is scanned instead. Value extraction is
**positional**, not column-indexed — `$` placeholders and NaN spacer columns
interleave inconsistently across real filings, but the count of meaningful tokens per
year-block is consistent within one table.

Item 6 is annual-only by construction; `fiscal_year` is mapped to that year's
`Dec-31` as a simplifying default, corrected in `fundamentals.py` for confirmed
non-calendar-fiscal-year companies (ADP, CRM, NTAP) by deriving the company's real
quarter-end template from whichever row proves the naive Dec-31 guess impossible.

### Tier 4 — 10-Q inline HTML (`sec/tenq.py`), 2001-2006, quarterly (Q1-Q3)

Fills real quarterly resolution into the same 2001-2006 window Item 6 only covers
annually. A 10-Q's income statement has a fundamentally different table shape than
Item 6's — a two-row period header (period-length row: "Three/Six/Nine Months Ended";
dates row below it) with each period appearing *twice* (current-quarter + prior-year
comparative), rather than Item 6's single row of bare years. `parse_period_header()`
locates these blocks; `find_statement_table()` scores candidates by block-count first
(the equivalent of Item 6's year-count), explicitly rejecting a common-size
(percentage-of-revenue) MD&A table that matches the same keywords by checking whether
`%` placeholders outnumber `$` placeholders table-wide.

Scope is deliberately narrow: income statement only (`net_revenue`, `net_income`,
`cost_of_revenue`), extracted as directly-printed discrete 3-month figures (no
YTD-differencing needed, unlike EX-27). Cash-flow and balance-sheet figures are not
attempted — different table shapes not yet verified against live data.

### Combining the tiers: `sec/fundamentals.py`

`build_company_fundamentals(cik, filings)` builds all four tiers, then:

1. **Priority on overlap**: XBRL > EX-27 > tenq > Item 6 (`_TIER_PRIORITY`) — richer/
   more-reliable sources win when two tiers happen to describe the same period.
2. **Cross-tier Q4 derivation** (`_derive_annual_q4`): where tenq covers exactly 3 real
   quarters nesting inside an Item 6 fiscal year, derives Q4 = FY total − (Q1+Q2+Q3),
   with several independent guards (quarter spacing 60-120 days, derived revenue a
   plausible 0-60% share of the FY total) — the same shape of check as the XBRL tier's
   own Q4 derivation, just across tiers instead of within one.
3. **Predecessor-entity cutoffs** (`PREDECESSOR_CUTOFFS`): ~37 CIKs are spinoffs/
   post-bankruptcy successors whose SEC XBRL data blends in a legally different
   predecessor's pre-separation financials (confirmed via Form 10-12B/G filing type or
   independent verification that the pre-separation business still trades separately
   today, e.g. Alcoa Corp vs. Arconic). Rows before the entity's real formation date
   are dropped, never blended.
4. **Implausible-value floors** (`_reject_implausible_floors`): a company that cleared
   the universe gate cannot genuinely have $20 of total assets — confirmed on CVBF's
   item6 rows (`total_assets` reading `0.0`/`20.0` against a real ~$6.5B) and BPOP's
   `net_income` reading 740 against ~$100M+ elsewhere — per-filing unit-multiplier
   misapplications. Applied per-tier *and* on the final combined result, since
   `_derive_annual_q4`'s own subtraction can produce a fresh implausible value no
   earlier pass could have caught.
5. **Cross-tier period clustering** (reusing `companyfacts.cluster_period_ends`):
   Item6's Dec-31-rounded dates and XBRL/EX-27's exact fiscal-calendar dates can
   describe the same real quarter a few days apart — confirmed on 40 real
   tier-boundary duplicates (AAPL, INTC, JNJ, MAR, CSX) before this was added.
6. **Final invariant check**: any row where `end > fundamentals_available_date`
   (a genuine upstream tagging error — confirmed on Walmart's own real XBRL, a fact
   filed 9 months *before* the period it claims to describe) is dropped and logged,
   not "fixed" — there's no correct value to derive for a source-data anomaly.
7. **`shares_outstanding` re-check across the whole combined history**
   (`reject_sequential_outliers`, again): a value now arrives from up to 4 independent
   sources (XBRL's own tags plus three pre-2009 tiers' cover-page parses,
   `sec/cover_page.py`), so a cover-page misparse from one tier is judged against the
   company's *entire* real history, not just its own narrow slice.

`collect_fundamentals_us()` is the batch driver — `ThreadPoolExecutor` over tickers
(I/O-bound; `sec/http.py`'s single lock still enforces SEC's 10 req/s cap globally
across every thread, so concurrency overlaps latency, doesn't lift the cap). Per-ticker
failures are caught and logged, never crash the batch. `sec/http.py` also caches every
`/Archives/` document fetch on disk (gzip, keyed by URL hash) — those documents are
permanently immutable once filed, and a full fundamentals *rebuild* (routine after any
derivation fix) would otherwise re-download identical decades-old text every time.

## `sec/cover_page.py` — shares outstanding, pre-2009

None of the three pre-2009 tiers had a shares-outstanding source (EX-27 Article 5
never carries one; Item 6/10-Q never attempted it), which meant `market_cap`/`pl`/
`earnings_yield_vs_selic` read 0% populated before 2009. This module regex-parses the
mandatory cover-page shares-outstanding statement out of text every tier *already
fetches* (the full submission text) — zero new HTTP calls. Four template patterns
(three individually verified against live AAPL/XOM filings), each requiring the
"as of" date to fall within `[-5, +270]` days of the filing's own date — rejects a
stray, unrelated date elsewhere in the document. Deliberately does not sum multi-class
share counts (e.g. dual-class Class A/B) — returns only the first class matched, a
coverage gap for those names, not a wrong number.

## Stage 2: what's genuinely different in `build_us_dataset.py`

Everything not listed here (price technicals, dividend features, cross-sectional
features, cleaning, the memory-bounded chunked build) is reused unchanged from the BR
build. Deliberately **skipped**: split/continuity repair (no US corporate-events feed
to drive it) and the BR filing-lag gate (US fundamentals already carry a real
point-in-time `fundamentals_available_date` from SEC's own `filed`; the BR 180-day
gate would delete 27.7% of real US rows — measured).

- **Sector**: `sic_to_sector()` maps SIC codes to ~10 coarse SEC-defined divisions
  (finer `sic_description` — 399 distinct values — is kept as its own column but is
  too granular for `cross_sectional.py`'s per-sector z-scores).
- **Macro merge** (`merge_macro_us`): emits columns literally named `selic`/`ipca` (not
  renamed) so `compute_macro_features`/`earnings_yield_vs_selic` work with zero
  edits — `selic` ← `DTB3` (already daily, converted to a daily-equivalent rate),
  `ipca` ← `CPIAUCSL` month-over-month % change, shifted forward by a 15-day
  publication lag before merging (CPI is released ~2 weeks after month-end; without
  the shift, `merge_asof` would leak a future reading into an earlier trade date).
  `cdi` has no US equivalent and is simply not emitted.
- **Daily valuation ratios** (`compute_valuation_daily_us`): computed fresh from the
  daily close, not rescaled from a vendor-provided ratio the way BR's
  `recompute_valuation_daily` works — SEC fundamentals carry no price/market_cap at
  all (measured 0% coverage). This also sidesteps BR's known mid-quarter-split skew
  entirely. `ebitda` isn't collected (no D&A concept mapped), so EBITDA-derived ratios
  stay NaN in this build.
- **Universe gate** (`build_universe_gate_from_files`): a lifetime per-ticker
  statistic (≥250 price rows, median close ≥ $1, median dollar volume ≥ $1M) computed
  from a column-projected per-file scan (`close`/`volume` only) *before* any full
  price load — loading the full ~9,593-ticker universe just to gate it down to ~2,960
  would itself OOM (measured ~16GB peak vs. ~8GB available).
- **Non-common share-class filtering** (`_is_non_common`): preferred shares and a
  handful of ETNs/baby bonds crosswalk to their issuer's CIK and inherit the common
  stock's fundamentals against their own unrelated price series — confirmed 176
  tickers sharing just 59 CIKs this way, with one alone (`BAC-PL`) accounting for
  2,687 of the dataset's `market_cap > $10T` rows. Genuine dual-class *common* stock
  (BRK-A/BRK-B, BF-A/BF-B) is deliberately kept — real equity, just sharing a CIK.
- **Batched, per-file loading throughout `main()`**: the universe gate, the
  no-fundamentals filter, and Pass 1's feature computation all read narrow column
  projections or per-batch files rather than holding the full ~15.4M-row/~190-column
  panel resident at any point — see `docs/US_DATASET_BUILD_PLAN.md` §8 for the
  measured OOM incidents this design fixes.

## Known limitations (current, not historical)

- Crosswalk is tier-1 only (current listings) — a delisted company's ticker cannot be
  recovered at all yet; `survivorship_coverage` in the manifest is a measured lower
  bound, not the true number.
- `net_revenue` is unpopulated for ~9.2% of tickers, clustered in banks/thrifts/
  mortgage REITs/BDCs/GSEs, which report a net interest-income spread instead of gross
  revenue — deliberately not backfilled (would corrupt margin/P-S ratios).
- `ebitda` is not collected on the US side at all (no D&A XBRL concept mapped yet).
- tenq.py covers income-statement lines only; cash-flow and balance-sheet figures for
  2001-2006 quarters are not attempted.
- Multi-class share counts on pre-2009 cover pages return only the first class
  matched, not a sum.
- Item 6's fiscal-year → date mapping assumes a Dec-31 calendar year unless a specific
  row proves that impossible for the company; the correction is templated per-CIK from
  whichever row triggers it.

## Where things live

```
src/data_collection/
  us/pipeline.py        orchestration CLI, 6 run_* steps
  us/fred_collectors.py FRED macro
  sec/crosswalk.py       tier-1 ticker <-> CIK (survivor-only)
  sec/universe.py        point-in-time filer roster (survivorship-bias-free)
  sec/http.py            shared throttled GET + Archives cache
  sec/company_info.py    SIC code/description per CIK
  sec/cover_page.py      shares-outstanding regex parser (pre-2009 tiers)
  sec/companyfacts.py    XBRL tier (2007/2009+)
  sec/fds.py             EX-27 tier (1995-2000)
  sec/selected_financial_data.py   Item 6 tier (2001-2006, annual)
  sec/tenq.py            10-Q inline-HTML tier (2001-2006, quarterly)
  sec/fundamentals.py    combines all 4 tiers per CIK

src/build_dataset/
  build_us_dataset.py    US-specific Stage 2 additions (sector, macro, valuation, gate)

data/raw/us/             gitignored, rebuildable (see CLAUDE.md "Data on Disk")
  sec/                   crosswalk, full-index cache, roster, company_info, archive_cache
  prices/, dividends/, fundamentals/, macro/
```

Run commands: see CLAUDE.md's "Run Commands" → Stage 1/Stage 2, US sections.
