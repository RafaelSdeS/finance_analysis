# Data Vendors: Roles, Defaults, and Known Errors/Gaps

Reference catalog, not a narrative — one section per vendor, each with what it's used
for, what `DATA_SOURCE` routes to it by default, and every measured error/gap on
record with a pointer to where it was found. For the *conceptual* story of why the
project ended up with this many vendors (the "active is leakier than it sounds"
framing, corporate-action mechanics, the vendor-mismatch investigation that justified
splitting sources by data type), read `DATA_COLLECTION_LEARNINGS.md` first — this doc
is the lookup table you come back to afterward.

Current `DATA_SOURCE` routing (`src/data_collection/config.py`), BR market:

| Data type | Default vendor | Alternative (opt-in) |
|---|---|---|
| Prices | yfinance | BolsAI |
| Dividends / splits | yfinance | BolsAI |
| Fundamentals | CVM | BolsAI, yfinance (**never** — see below) |
| Company info / sector / status | CVM | BolsAI (stale snapshot, not refreshed) |
| Macro (SELIC/CDI/IPCA) | BCB SGS | — (sole source) |

US market: yfinance (prices/dividends/splits), SEC EDGAR (fundamentals, tiered),
FRED (macro) — no paid vendor in the US path.

---

## BolsAI (paid, `.env` key required)

**Role today:** not the default for anything. Every `DATA_SOURCE` entry points at a
free vendor; `pipeline.py`'s `needs_bolsai` check only warns (doesn't hard-fail) when
no key is set. Every BolsAI collector (`br/collectors.py`) stays importable — reachable
by flipping a single `DATA_SOURCE` entry, key required only for that data type. Exit
rationale: `docs/archive/BOLSAI_EXIT_PLAN.md`.

**Why it was ever the default:** the only vendor with deep historical coverage for
companies no longer listed — free sources' crosswalks are survivor-style and yfinance
drops a symbol the moment it stops trading. Genuinely irreplaceable for that one slice;
not worth paying for anything a free source already covers as well or better.

**Caps:** prices `limit<=5000`, fundamentals `limit<=88` (code uses 80). ~€0.10/1K calls.

**API mechanics** (`client.py` + `br/collectors.py`):
- Base URL `https://api.usebolsai.com/api/v1`, auth via `X-API-Key` header
  (`client.make_client(config.BOLSAI_BASE, config.BOLSAI_API_KEY)`) — every other
  vendor here is keyless, this is the only header-auth one.
- Endpoints actually called: `GET /stocks/` (paginated ticker list, `limit`/`offset`),
  `GET /stocks/{ticker}/history` (prices), `GET /fundamentals/{ticker}/history`
  (`limit` capped at 80), `GET /companies/`, `GET /dividends/{ticker}` (`years` param).
- All requests go through the shared `client.get_json()`: retries `MAX_RETRIES=3`
  attempts, exponential backoff `min(BACKOFF_BASE=1 * 2**attempt, BACKOFF_MAX=30)`
  seconds, retried on `{429, 500, 502, 503, 504}` and on `httpx.ConnectError` /
  `ReadTimeout` / `RemoteProtocolError`. Any other 4xx raises immediately
  (`raise_for_status()`), no retry. `HTTP_TIMEOUT=60`s per request.
- No BolsAI-specific pagination/chunking logic beyond what each collector does with
  `limit`/`offset` — unlike BCB (below), this client doesn't chunk by date range.

**How to use:**
1. `cp .env.example .env` and add `BOLSAI_API_KEY=sk_...`.
2. Flip the relevant `DATA_SOURCE` entry in `src/data_collection/config.py` (default is
   `{"prices": "yfinance", "fundamentals": "cvm", "dividends": "yfinance"}`) to
   `"bolsai"` for just the data type you want routed there — don't flip fundamentals to
   BolsAI for BR without re-reading the exit plan first.
3. Run the normal pipeline: `python -m src.data_collection.br.pipeline --mode full_scale`
   (backfill) or `--mode prototype --tickers PETR4 VALE3` (small test). The dispatch to
   BolsAI vs. the free vendor happens inside `pipeline._collect`, transparent to the CLI.
4. Individual collectors (`collect_prices`, `collect_fundamentals`, `collect_company_info`,
   `collect_dividends`, `collect_corporate_events`, `collect_sectors`) live in
   `src/data_collection/br/collectors.py` and can be called directly for one-off scripts.

**Known errors/gaps:**
- Fundamentals flows were a near-coin-flip mix of TTM vs. point-in-time per ticker as
  BolsAI itself stored them — corrupted cross-sectional comparisons until CVM
  standardized everything to TTM. (`docs/archive/BOLSAI_EXIT_PLAN.md` Task 0/1)
- `/fundamentals/history` doesn't preserve filing versions — returns the latest
  restatement, not what was actually filed at v1. No fix possible without sourcing CVM's
  raw ZIPs directly; not yet quantified. (CLAUDE.md, "Lookahead / point-in-time
  integrity")
- `adj_close`/`adj_open`/`adj_high`/`adj_low` are 2-decimal precision — a share of
  deep-history microcaps underflow that floor, rounding to `0.00` or pinning at a tiny
  constant. Not fixable by reprocessing; `compute_price_features()` masks non-positive
  `adj_close` before `log()` and flags `adj_close_precision_degraded`. Example ticker:
  LUXM4, 289 non-positive `adj_*` rows — documented "flag only, no repair" decision.
  (`docs/archive/DATA_VERIFICATION_2026-08-22.md`)
- Implied cumulative dividend adjustment in `adj_close` is ~5pp richer (median) than the
  raw dividends table alone explains — likely bonus shares / subscription rights not
  captured in the dividends feed. Do **not** recompute `adj_close` from the dividends
  table; that would under-adjust and regress returns. `validate_vs_yfinance.py` already
  skips `adj_close` cross-validation for this reason.
- Dividend endpoint returns annual per-year summaries, not individual payment records —
  no ex-date, no pay-date. Fine for a coarse yield estimate, not for anything needing
  payment-level timing. (`DATA_COLLECTION_LEARNINGS.md` §2)
- "Rename phantom" failure mode: can silently resolve a retired ticker code to a live
  successor company's current data, rather than erroring. (`DATA_COLLECTION_LEARNINGS.md`
  §2, §6)
- WDCN3 quarantined: unfixable split corruption, no amount of repair logic resolves it.
- Confirmed vendor-side gap-padding artifacts on 9 tickers (BALM4, BSLI3, CALI3, MNPR3,
  NORD3, NUTR3, RSUL4, UGPA3, VULC3) — flat-run same-day-close-ratio-near-power-of-ten
  artifacts, "no fix available from this vendor for this window."
  (`docs/archive/DATA_VERIFICATION_2026-08-22.md`)

---

## yfinance (free, keyless)

**Role:** default for BR *and* US prices, dividends, splits — full history to 2000.
In practice the most reliable source for exactly that slice of data in both markets.

**API mechanics** (`yf/_common.py` + `yf/{prices,dividends}.py`):
- Not a REST/JSON call at all — goes through the `yfinance` Python library
  (`Ticker.history(actions=True)`, which scrapes Yahoo's own internal endpoints), so
  there's no shared `client.py`/`httpx` involvement and no typed HTTP exceptions to
  branch on. Symbol mapping: `_yf_symbol()` appends `config.YF_SUFFIX=".SA"` for BR
  tickers (via `TICKER_ALIASES` for renamed ones), no suffix for US.
- Retry: `_retry()` wraps every call, `config.YF_RETRIES=3` attempts,
  `config.YF_RETRY_SLEEP=2` seconds doubling each attempt (`2s, 4s`) — separate,
  smaller retry policy than `client.py`'s, "no typed exceptions worth special-casing."
  `retry_on_empty=True` (prices only) also retries an exception-free but empty
  `DataFrame` — confirmed real transient failure mode at US scale (QCOM, an
  8,714-row ticker, returned empty on attempt 1, succeeded on manual retry).
- No official rate limit documented by Yahoo; this project doesn't throttle requests
  to it beyond the retry backoff above.
- Full-span refetch, not incremental: because `auto_adjust=True` recomputes the whole
  batch's adjustment basis relative to "now" on every call, the yfinance-sourced part
  of a ticker's price history is **re-fetched from its earliest yfinance row every
  run** (once any exists on disk), not just from the last checkpoint — the one
  collector here that deliberately doesn't do incremental fetch, so a dividend paid
  after a prior run still propagates back through already-stored `adj_close`. A junction
  reconciliation step (`_reconcile_yfinance_junction`) rescales the freshly-fetched
  batch to match a frozen BolsAI-era basis at the handoff date, where one exists.
- **Volume is split-adjusted, like the prices.** Until 2026-12-23 it was stored as raw, which leaked each ticker's future
  splits into `traded_amount` and the liquid universe. Now both are converted back to what was traded at the time.
- **Some old stretches are on the wrong scale** by a constant factor, with no split to explain it: UGPA3 before
  2021-06-28 (0.46x BolsAI's price), NATU3 before 2025-07-02 (3.37x). Not repaired yet, see `NEXT_STEPS.md`.
- Response repair before validation: `_repair_bad_ohlc()` collapses rows with
  non-positive or bracket-violating OHLC to `Close`; `_drop_incomplete_today()` strips
  a still-forming live bar.

**How to use:**
- No key needed. Free, keyless, no `.env` setup.
- BR: runs automatically as the default `prices`/`dividends` source inside
  `python -m src.data_collection.br.pipeline --mode {full_scale,update,prototype}`, and
  is the *only* thing `python -m src.data_collection.refresh` uses for BR
  prices/dividends (tail-only top-up, no BolsAI key required at all for that path).
- US: `python -m src.data_collection.us.pipeline --steps prices dividends` (or omit
  `--steps` to run all six US stages). Use `--tickers` to scope to a subset, `--dry-run`
  to preview.
- Shared low-level functions if you need them directly:
  `src/data_collection/yf/prices.py` (`collect_prices_yf`),
  `yf/dividends.py` (`collect_dividends_yf`, `collect_splits_yf`).
- Delisted BR names: the `delisted` step of `--mode full_scale` (BolsAI, needs a key), or
  `python -m src.data_collection.br.collect_delisted` on its own.

**Known errors/gaps:**
- **Must not be used for BR fundamentals** (`DATA_SOURCE["fundamentals"]` defaults to
  `"cvm"`, never `"yfinance"`, for BR). Two independent, unrelated reasons on record:
  1. Point-in-time balance-sheet items (equity, total_assets) observed dropping ~5x in
     a single quarter with no real event behind it — "BUG-1" in
     `docs/archive/BOLSAI_EXIT_PLAN.md`, regression-tested in
     `tests/data_collection/test_cvm_statements.py`.
  2. **ADR currency mislabeling** (found 2026-08-22): for BR tickers that are also
     US-listed ADRs, `quarterly_balance_sheet`/`quarterly_financials` silently serve the
     **ADR's USD-denominated figures** under the BR `.SA` symbol, while
     `info['financialCurrency']` still (wrongly) reports `"BRL"` — that field can't be
     used to auto-detect the bug. Confirmed on VALE3 (ADR `VALE`) and PETR4/PETR3 (ADR
     `PBR`/`PBR.A`): ratio CVM/yfinance ≈ 5.19–5.3, matching the BRL/USD FX rate exactly
     (e.g. VALE3 2026-06-30 equity: CVM R$201.47B vs. yfinance-labeled R$38.01B). 14
     other dual-listed pairs checked clean (ratio 1.00–1.24, ordinary noise): ITUB4,
     BBDC4/3, ABEV3, SBSP3, CMIG4, BRKM5, GGBR4, CSNA3, TIMS3, UGPA3, VIVT3, PCAR3,
     MBRF3, SUZB3. Separate unrelated gap found in the same pass: EMBR3 (ADR `ERJ`)
     returns a completely empty `quarterly_balance_sheet` index — missing data, not a
     currency mismatch. **Zero impact on the shipped dataset** as long as
     `DATA_SOURCE["fundamentals"]` stays `"cvm"` for BR; re-check any BR/ADR pair first
     if that switch is ever flipped, including any future BR/ADR addition. Prices and
     `info['currency']` are unaffected — verified correctly BRL. US fundamentals are
     unaffected (separate `sec/` pipeline). Full writeup:
     `docs/archive/DATA_VERIFICATION_2026-08-22.md`.
- Only ever describes *currently listed* companies — a retired ticker symbol returns
  nothing. Can't answer "what did a delisted company look like" on its own; that's
  BolsAI's (BR) or Alpha Vantage's (US, impractically rate-capped — see below) job.
- Deep-history, very-low-priced (microcap) names underflow displayed decimal precision
  the same way BolsAI's does — a vendor floor, not a bug in this project's handling.
- Edge cases fixed 2026-07-28 (all in `src/data_collection/yf/`): full-span refetch each
  `--mode update` run so a late dividend still propagates into stored history; a live
  still-forming "today" bar dropped before validation (`_drop_incomplete_today()`); an
  empty-but-no-exception response retried instead of read as "no coverage"
  (`retry_on_empty`); OHLC bracket violations (not just non-positive values) repaired
  (`_repair_bad_ohlc`).

---

## CVM — Comissão de Valores Mobiliários (Brazil's securities regulator; free, keyless)

**Role:** default BR fundamentals source (strict superset of BolsAI's own depth — both
start 2010-12-31), and since 2026-08-19 also the source for `company_info`'s
`status`/`sector` refresh. Flows standardized to TTM regardless of what BolsAI itself
stored per-ticker. The authoritative record of what a company actually filed, when, and
its real registry identity (tax ID / CNPJ, sector, active/cancelled status).

**API mechanics** (`cvm/http.py`):
- Not a per-record API at all — it's whole-year ZIP downloads. URL shape:
  `https://dados.cvm.gov.br/dados/CIA_ABERTA/DOC/{DOC}/DADOS/{doc}_cia_aberta_{year}.zip`
  where `{DOC}` is `FCA`/`DFP`/`ITR`/`FRE`; each zip holds one or more semicolon-
  delimited, **latin-1**-encoded CSVs read via `zipfile`+`csv.DictReader`
  (`read_csv()`), not `pandas.read_csv` directly. `fetch_csv_url()` is the one
  exception — a single flat CSV (`cad_cia_aberta.csv`, the company-master registry),
  same retry policy.
- No auth, no rate limit encountered/enforced — `TIMEOUT=(15, 120)` (connect, read),
  `RETRIES=2` extra attempts (3 total) on `requests.RequestException`, no backoff
  sleep between attempts (unlike every other vendor here). A 404 means "year not
  published yet" and returns `None`, not an error — every caller is expected to
  handle that as a normal stop condition, not a failure.
- `START_YEAR=2010` is the zip-existence floor only — doesn't mean every *field* is
  usable from 2010 (see the `Codigo_Negociacao` 2010–2017 gap below).
- One collection run = one zip per document type per year, so a full-history rebuild
  fetches ~15 years × 4 doc types ≈ 60 requests total, not thousands — cheap enough
  that `collect_statements()`/`collect_shares()`/`build_crosswalk()` cache-and-skip
  every year except the current one and just re-run in full each `--mode update`.

**How to use:**
- No key needed.
- Runs automatically as the default `fundamentals`/`company_info` source inside
  `python -m src.data_collection.br.pipeline --mode {full_scale,update,prototype}` (it's
  what `DATA_SOURCE["fundamentals"]="cvm"` routes to). `full_scale` rebuilds the whole
  crosswalk, delisted companies included; the other modes cover ATIVO tickers only.
- One stage only: `python -m src.data_collection.br.pipeline --mode full_scale --steps fundamentals`
  (also `filing_dates`, `company_info`).
- Individual re-collectible steps (`collect_statements()`, `collect_shares()`,
  `build_crosswalk()`) cache-and-skip every year except the current one, so re-running
  them is cheap — `--mode update` already re-runs the CVM fundamentals stage
  automatically each time.
- Submodules if you need one piece directly: `src/data_collection/cvm/{http,crosswalk,
  statements,shares,ratios,company_info,filing_dates,delistings}.py`.

**Known errors/gaps:**
- `FCA`'s `Codigo_Negociacao` (the ticker code field itself) is **100% blank in every
  filing 2010–2017**, populated only from 2018 on (verified live 2026-08-15, not just
  cached data). The crosswalk's real recoverable floor is **2018**, not
  `cvm/http.py`'s nominal `START_YEAR=2010`.
- Survivor-style crosswalk: each year's filing reports the ticker code *as of that
  filing* only — a renamed/delisted ticker stops appearing in any subsequent year, and
  no amount of re-scanning later years recovers it. Confirmed: KROT3 appears in **zero**
  FCA years 2018–2026; only its 2019 rename COGN3 does.
- `status` (ATIVO/CANCELADA) is **company-level** (CNPJ), not ticker-level — it can
  correctly say a company is alive while being useless for identifying which ticker code
  it trades under today. A retired ticker code whose company keeps trading under a new
  one still reads ATIVO at CVM. Mitigated (not solved) by
  `_REACTIVATION_STALE_DAYS` = 120: a ticker reactivating from non-ATIVO to ATIVO is
  only trusted if its own price history actually traded in the last 120 days.
  `terminal_events.find_rename_candidates()` surfaces these for hand-adding to
  `ticker_continuity.json` (e.g. KROT3→COGN3) — never auto-applied.
- `cad_cia_aberta.csv` (the cancellation-registry join in `cvm/delistings.py`) carries
  **duplicate rows per CNPJ** — stale pre-1978-rule registration episodes — and must
  keep the ATIVO/latest-cancellation row, not just deduplicate naively. It gives
  cancellation date/reason and current registry status, but no ticker-recovery path of
  its own.
- Dividend disclosures split across two formats with different strengths: one gives
  per-share, per-class amounts with real payment dates but only for a bounded historical
  window before that format was retired; a continuous but coarser alternative covers the
  years the first doesn't, but only as a total company-wide amount, no share-class
  breakdown, no payment date. Good for sanity-checking a total, not reconstructing a
  payment series. (`DATA_COLLECTION_LEARNINGS.md` §2)
- Quarantined regardless of source: WDCN3 (unfixable splits), CAMB4/LLIS3 (delisted,
  stale fundamentals), CCTY3 (feed isn't real trading data).
- Has no opinion on foreign (US) markets at all — SEC EDGAR fills the equivalent role
  there.

---

## BCB SGS — Banco Central do Brasil, Sistema Gerenciador de Séries Temporais (free, keyless)

**Role:** sole source for SELIC (policy/daily rate), CDI (interbank rate), IPCA
(inflation) — no vendor-comparison question here, only a correctness one.

**API mechanics** (`br/macro.py` + `client.py`):
- Base URL is built specially: `client.make_client("")` (no `base_url`) because BCB's
  real path — `bcdata.sgs.{series_id}/dados` — has a **dot** in it
  (`https://api.bcb.gov.br/dados/serie/bcdata.sgs.{id}/dados`), and `httpx`'s
  `base_url` joining would mangle a dotted path segment; the full URL is passed
  straight into `client.get_json()` instead.
- Params: `formato=json`, `dataInicial`/`dataFinal` in `dd/mm/yyyy` (BCB's own format,
  converted from ISO before the call). No auth, keyless.
- **Chunked by date, 10 days at a time** (`_chunk_dates(start, end, 10)`) — the only
  vendor here that deliberately paginates by date range rather than fetching a whole
  span in one call; each 10-day window is its own `get_json` (with its own retry
  budget from `client.py`: `MAX_RETRIES=3`, backoff `min(1*2**attempt, 30)`s).
- Two BCB-specific response quirks handled explicitly: a 404 means "no data published
  in this range" (e.g. a window that's entirely a weekend) and is swallowed, not
  raised; and BCB returns a **bare object instead of a list** when a range has exactly
  one data point — `collect_macro()` normalizes `dict -> [dict]` before extending rows,
  since naive iteration over a dict would corrupt the row with its own keys. Also:
  `client.get_json()`'s "retry on empty/non-JSON 200 body" branch exists specifically
  because BCB intermittently returns an empty 200 (comment in `client.py` names it).
- Numeric values arrive as **comma-decimal strings** (`"12,65"`) — converted via
  `.str.replace(",", ".")` then `pd.to_numeric` before use.

**How to use:**
- No key needed. `src/data_collection/br/macro.py` — the only live-by-default function
  in a module whose every sibling function otherwise needs a paid BolsAI key, which is
  why it was split out on its own.
- Runs automatically inside every `br/pipeline.py --mode {full_scale,update,prototype}`
  call and inside `python -m src.data_collection.refresh`; not something you normally
  invoke standalone. Series IDs are hardcoded (`selic=11`, `cdi=12`, `ipca=433`) — don't
  pass series numbers by hand.

**Known errors/gaps:**
- The real shortfall is entirely on the *consumer* side, not the vendor's: series IDs
  for superficially similar series can point at the wrong concept. Locked convention:
  `selic=11` (daily), `cdi=12`, `ipca=433`. **`432` is the annual policy *target*, not
  the traded series** — looks plausible, updates on a similar cadence, wrong number
  entirely if used by mistake.

---

## FRED — Federal Reserve Economic Data (US; free, keyless)

**Role:** US-market structural equivalent of BCB SGS — authoritative for public, free,
official US macro series (`fredgraph.csv`, no key). `us/fred_collectors.py`.

**API mechanics** (`us/fred_collectors.py` + `client.py`):
- Base URL `https://fred.stlouisfed.org/graph`, single endpoint `GET fredgraph.csv?
  id={series_id}` — no auth, no key (deliberately using the public CSV-export path,
  not FRED's documented key-gated JSON API). Returns the **entire series history in
  one request** (verified: `CPIAUCNS` → 1913-01-01..present, 1,363 rows in one call).
- Fetched via `client.get_text()` (not `get_json`) since the response is CSV, not
  JSON — same retry policy as everything through `client.py` (`MAX_RETRIES=3`,
  backoff `min(1*2**attempt, 30)`s on `{429,500,502,503,504}` and connection errors).
- **No incremental fetch at all** — unlike BCB's date-chunked catch-up, every run
  refetches the whole series unconditionally (cheap: ~1–2k rows, one request) and
  relies on `_merge_save`'s dedup to stay idempotent, same contract as every other
  collector's *output*, just reached differently on the *input* side.
- FRED-specific parsing: missing observations are the literal string `"."` in the CSV
  (not blank/NaN) — `pd.to_numeric(..., errors="coerce")` then `.dropna()` to clear
  them.

**How to use:**
- No key needed.
- Runs as the `macro` step inside `python -m src.data_collection.us.pipeline --steps
  macro` (or omit `--steps` to run all six US stages). Not normally called standalone.

**Known errors/gaps:**
- Same series-naming trap applies in principle — multiple similarly-named series can
  cover overlapping but distinct concepts.
- Macro series are routinely revised after first publication — a series pulled today can
  differ from what a market participant actually saw in real time on the original date.
  A subtler point-in-time risk than the price/fundamentals lookahead concerns elsewhere
  in this project; not currently guarded against in code.

---

## SEC EDGAR (US securities regulator's public filing system; free, keyless)

**Role:** US equivalent of CVM — authoritative for what a US-listed company actually
filed. Combines four tiers in `sec/`: `companyfacts.py` (XBRL, 2009+/IFRS), `fds.py`
(EX-27, 1995–2000), `selected_financial_data.py` (Item 6 annual, fills the 2001–2006
gap), `tenq.py` (10-Q inline-HTML, real Q1–Q3 resolution for that same window; Q4
derived cross-tier against Item 6's annual total). `fundamentals.py` combines all tiers
into one point-in-time `fundamentals_available_date`.

**API mechanics** (`sec/http.py`):
- No API key, but SEC requires a **descriptive `User-Agent`** identifying the
  requester (`config.SEC_USER_AGENT`, defaults to a placeholder — set a real
  contact-including value in `.env` before running at scale) and enforces a hard
  **10 req/s per IP** cap (verified: 429 on excess, per SEC's published fair-access
  policy).
- Endpoints hit, by module: `data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json`
  (`companyfacts.py`, XBRL tier), `data.sec.gov/submissions/CIK{cik:010d}.json`
  (`company_info.py`), `www.sec.gov/files/company_tickers.json` (`crosswalk.py`),
  `www.sec.gov/Archives/edgar/full-index/{year}/QTR{q}/master.idx` (`universe.py`,
  quarterly filing index), and `www.sec.gov/Archives/{filename}` for individual
  filing documents (`fds.py`, `selected_financial_data.py`, `tenq.py`).
- Throttling is **global and thread-safe** (`threading.Lock` around a shared
  `_last_request` timestamp): `_throttle()` enforces `MIN_INTERVAL=0.12`s between any
  two requests project-wide (SEC's 10 req/s floor is 0.1s; 0.12 leaves margin) —
  added specifically because `fundamentals.py` fans out across a `ThreadPoolExecutor`,
  where a non-atomic check-then-set would let concurrent threads burst past the cap.
- Retry: `RETRIES=2` extra attempts (3 total), `BACKOFF_BASE=2`s doubling (`2s, 4s`)
  *between* retries, separate from `_throttle()`'s per-request floor — a real bug
  fixed 2026-07-28: `raise_for_status()` used to run after the retry loop, so a
  transient 503 (confirmed on FLEX/SNPS) raised uncaught on the *first* attempt with
  no retry at all. A 404 returns `None` (a missing quarter/CIK is an expected outcome
  across ~130 quarters × thousands of CIKs), not an exception.
- **On-disk response cache**, scoped only to immutable `/Archives/` documents (not
  `data.sec.gov/api/xbrl/companyfacts`, which can change under restatements and must
  stay live): keyed by `sha256(url)`, gzipped text under
  `data/raw/us/sec/archive_cache/`, no expiry — a 1997 EX-27 exhibit cannot change
  once filed, so a full fundamentals rebuild (routine, since every derivation fix
  must reach already-collected companies too) skips re-downloading unchanged
  documents. A cache hit also skips `_throttle()` entirely, which is the actual
  speedup. 404s are deliberately never cached (could be a transient miss, not a
  permanent one).

**How to use:**
- No key needed.
- Runs as the `fundamentals`/`company_info` steps inside `python -m
  src.data_collection.us.pipeline --steps fundamentals company_info` (default ticker
  universe: on-disk priced set; override with `--tickers`). Omit `--steps` to run all
  six US stages (`universe`, `macro`, `prices`, `dividends`, `fundamentals`,
  `company_info`) in order; `--dry-run` previews without fetching; `--mode` sets the
  checkpoint namespace (default `us_full_scale_v2`).
- Individual tier modules if you need to debug one directly:
  `src/data_collection/sec/{http,universe,crosswalk,companyfacts,fds,
  selected_financial_data,tenq,fundamentals}.py`.

**Known errors/gaps:**
- Machine-readable structured filing format (XBRL) only exists for the last ~15 years.
  Older filings exist only in less-structured earlier-era formats, and there's a real
  gap window (2001–2006) where neither the newest structured format nor the oldest
  exhibit format cleanly applies — needs its own parsing approach (Item 6 annual +
  10-Q inline-HTML), not one clean API across the whole timeline.
- `crosswalk.py`'s tier-1 crosswalk (`company_tickers.json`) is **current-listings-only**
  by construction — the same survivor-style trap as CVM's crosswalk. A delisted
  company's identifier drops out of the current roster. Accepted tradeoff as of
  2026-07-29 (`docs/archive/US_COLLECTOR_FIX_PLAN.md` §4); free delisted-price recovery exists
  via Alpha Vantage but is rate-capped at 25 req/day, impractical at this universe's
  scale. `sec/universe.py` separately builds a genuinely survivorship-bias-free roster
  (every CIK that filed a 10-K/10-Q since 1994) purely to *measure* the gap —
  `build_us_dataset.py` records the per-year coverage ratio as the manifest's
  `survivorship_coverage` field.
- Extensive tier-specific bug log (parsing edge cases per format era):
  `docs/archive/US_EQUITIES_EXPANSION_PLAN.md`.

---

## Alpha Vantage (free tier, API key) — evaluated, not integrated

**Role:** the only free source considered for delisted-*US*-ticker price recovery
(closest US analogue to what BolsAI does for BR).

**API mechanics:** none implemented. `config.py` already declares
`ALPHAVANTAGE_API_KEY = os.environ.get("ALPHAVANTAGE_API_KEY")` as a placeholder, but
nothing in the codebase reads it (verified: zero references outside `config.py`) — no
base URL, endpoint, retry policy, or throttling exists yet.

**How to use:** no code path exists — not wired into any collector. Would need a new
module under `src/data_collection/us/` (following the `client.py`/`sec/http.py`
retry-wrapper pattern already established for every other vendor) plus a free API key
from Alpha Vantage's own site (`.env`'s `ALPHAVANTAGE_API_KEY` slot already reserved)
if ever picked back up.

**Known gap:** rate-capped at 25 requests/day — impractical at the ~10,432-ticker full
US universe scale. Not wired into any collector; `sec/crosswalk.py`'s survivor-only
scope is the accepted tradeoff instead. (`docs/archive/US_COLLECTOR_FIX_PLAN.md` §4)

---

## Not used

**FIIs (Brazilian real-estate investment funds)** — deferred entirely, stocks only, no
vendor evaluation done. Revisit if scope expands to mixed-asset.

---

## Cross-references

- Conceptual/narrative version of this material, plus corporate-action and
  delisting-taxonomy context: `DATA_COLLECTION_LEARNINGS.md`.
- BolsAI-off-by-default migration rationale and task list: `BOLSAI_EXIT_PLAN.md`.
- Unit-scale and periodicity conventions that some of the above bugs violated:
  `DATA_LAYER_CORRECTNESS_PLAN.md`.
- Live US collection bug tracker (crosswalk scope, staleness policy, per-tier fixes):
  `archive/US_COLLECTOR_FIX_PLAN.md`, `archive/US_EQUITIES_EXPANSION_PLAN.md`.
- Dated point-in-time findings (ADR currency bug, stale-build detection):
  `DATA_VERIFICATION_2026-08-22.md`.
- CLAUDE.md's "Data sources & limits" and "Lookahead / point-in-time integrity"
  sections carry the same facts in the terser form used for day-to-day reference.
