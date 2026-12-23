# Graph Report - finance_analysis  (2026-12-23)

## Corpus Check
- 205 files · ~240,397 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 2301 nodes · 4237 edges · 137 communities (115 shown, 22 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 68 edges (avg confidence: 0.75)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `1b044d8e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- portfolio: Alpha
- tests/data_collection: Test Sec Companyfacts
- data_collection/sec: Universe
- data_collection/yf: Common
- data_collection: Checkpoint
- data_collection: Validate
- build_dataset: Quality Filters
- tests/data_collection: Test Pipeline Dispatch
- portfolio: Backtest
- CLAUDE
- tests/build_dataset: Test Merge
- tests/build_dataset: Test Top Traded Quality
- tests: Run All
- tests/build_dataset: Test Features
- data_collection/cvm: Ratios
- build_dataset: Cagr Handler
- tests/data_collection: Test Sec Selected Financial Data
- portfolio: Visualize Portfolio
- portfolio: Universe
- data_collection/cvm: Statements
- portfolio: Metrics
- tests/build_dataset: Test Features (2)
- tests/data_collection: Test Sec Fds
- tests/data_collection: Test Sec Fundamentals
- tests/build_dataset: Test Features (3)
- tests/build_dataset: Test Build Us Dataset
- data_collection/cvm: Sectors
- tests/build_dataset: Test Repair
- data_collection/sec: Fds
- tests/build_dataset: Test Cross Sectional
- tests/build_dataset: Test Compute Features Chunked
- build_dataset: Terminal Events
- data_collection/sec: Selected Financial Data
- tests: Test Utils
- data_collection/sec: Tenq
- tests/build_dataset: Test Universe Integrity
- build_dataset: Scale Features
- data_collection/sec: Crosswalk
- tests/build_dataset: Test Quality Filters
- portfolio: Artifacts
- tests/build_dataset: Test Features (4)
- tests/data_collection: Test Cvm Filing Dates
- tests/build_dataset: Test Manifest
- build_dataset: Manifest
- tests/build_dataset: Test History Relative
- tests/data_collection: Test Sec Cover Page
- portfolio: Contrarian
- data_collection: Config
- tests/data_collection: Test Sec Tenq
- build_dataset: Build Us Dataset
- tests/build_dataset: Test Dataset Versioning
- tests/build_dataset: Test Scale Features
- tests/build_dataset: Test Manifest Drift
- tests/data_collection: Validate Us Vs Vendor
- data_collection: Storage
- tests/build_dataset: Test Clean
- tests/data_collection: Test Client Fail Fast
- data_collection/us: Pipeline
- tests/data_collection: Test Prices Consecutive Failures
- tests/build_dataset: Test Artifact Coherence
- tests/data_collection: Test Prices Collect Dividends
- tests/data_collection: Validate Vs Yfinance
- tests/data_collection: Test Collect Delisted
- tests/data_collection: Test Refresh Folded Dividends
- tests/data_collection: Test Sec Company Info
- tests/data_collection: Test Refresh Tail Only
- tests/build_dataset: Test Loaders
- scripts/inspect: Inspect All Data
- tests/build_dataset: Test Unit Scale Invariants
- build_dataset: Build Us Dataset (2)
- data_collection/sec: Fds (2)
- tests/api: Bolsai Api Validator
- tests/data_collection: Test Prices Negative Cache
- scripts/inspect: Inspect Company Info
- data_collection/cvm: Statements (2)
- data_collection/one_off: Fix Mrfg3 Adj Close
- tests/build_dataset: Test No Hardcoded Data Paths
- tests/data_collection: Test Prices Yf Skip Existing
- Requirements
- Misc
- tests/api: Bolsai Api Macro Depth
- tests/api: Bolsai Api Price Depth
- tests/api: Bolsai Test Cagr
- tests/data_collection: Test Prices Concat Dtype
- Requirements (2)
- data_collection/br: Stats
- Misc
- data_collection/yf: Init
- tests/build_dataset: Test Features (5)
- tests/build_dataset: Test Features (6)
- tests/build_dataset: Test Features (7)
- tests/build_dataset: Test Features (8)
- Misc
- Misc
- .github/workflows: Ci
- Misc
- Misc
- Requirements (3)
- Requirements (4)
- data_collection/br: Collect Delisted
- data_collection/br: Collect Delisted (2)
- data_collection/br: Collectors
- data_collection/br: Collectors (2)
- data_collection/br: Collectors (3)
- data_collection/br: Collectors (4)
- data_collection/br: Collectors (5)
- data_collection/br: Collectors (6)
- data_collection/br: Collectors (7)
- data_collection/br: Cvm Statements
- data_collection/br: Pipeline
- data_collection/br: Stats (2)
- data_collection/br: Stats (3)
- data_collection/br: Stats (4)
- data_collection/cvm: Init
- Misc
- data_collection: Init
- data_collection/one_off: Init
- Misc
- Misc
- Misc
- Misc
- Misc
- Misc
- Misc
- Misc
- Misc
- Misc
- Misc
- Misc
- load_statements
- Misc
- Misc
- Misc
- Misc

## God Nodes (most connected - your core abstractions)
1. `compute_price_features()` - 34 edges
2. `approx()` - 32 edges
3. `build_company_fundamentals()` - 25 edges
4. `print_check()` - 25 edges
5. `compute_advanced_features()` - 24 edges
6. `main()` - 21 edges
7. `compute_ratios()` - 21 edges
8. `get()` - 21 edges
9. `_merge_save()` - 21 edges
10. `main()` - 21 edges

## Surprising Connections (you probably didn't know these)
- `test_bare_object_response()` --calls--> `collect_macro()`  [EXTRACTED]
  tests/data_collection/test_macro_bare_object.py → src/data_collection/br/macro.py
- `test_missing_observation_and_rename()` --calls--> `collect_macro_us()`  [EXTRACTED]
  tests/data_collection/test_fred_collectors.py → src/data_collection/us/fred_collectors.py
- `test_prices_clean()` --calls--> `validate_prices()`  [EXTRACTED]
  tests/data_collection/test_br_data_quality.py → src/data_collection/validate.py
- `test_forced_exit_and_compounding()` --indirect_call--> `equal_weight_fn()`  [INFERRED]
  tests/portfolio/test_backtest.py → src/portfolio/backtest.py
- `pytest==8.3.4` --conceptually_related_to--> `"No test framework" testing philosophy (plain python scripts)`  [AMBIGUOUS]
  requirements.txt → CLAUDE.md

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Stage 2 Data-Integrity Guarantees** — claude_no_lookahead, claude_unadjusted_split_repair, claude_ticker_continuity_splicing, claude_status_lookahead_trap [INFERRED 0.85]
- **Three-Stage Pipeline Documentation Set** — claude, docs_readme [INFERRED 0.85]

## Communities (137 total, 22 thin omitted)

### Community 0 - "portfolio: Alpha"
Cohesion: 0.10
Nodes (35): DataFrame, Series, optimizer.py -- the cost-aware convex program:      maximize_w  a^T w - (lam/2), alpha: expected return of each asset in the current universe, incl. `cash_key`., solve(), make_full_weights_fn(), DataFrame, Timestamp (+27 more)

### Community 1 - "tests/data_collection: Test Sec Companyfacts"
Cohesion: 0.07
Nodes (68): _annual_only(), as_first_reported(), cluster_period_ends(), _derive_q4(), extract_line_items(), _facts_to_frame(), _period_months(), DataFrame (+60 more)

### Community 2 - "data_collection/sec: Universe"
Cohesion: 0.06
Nodes (50): Response, collect_company_info(), DataFrame, ticker -> CIK (tier-1 crosswalk) -> submissions.json -> sic/sicDescription., fetch_companyfacts(), build_crosswalk_tier1(), DataFrame, CIK -> ticker for every currently-listed company (survivors only). (+42 more)

### Community 3 - "data_collection/yf: Common"
Cohesion: 0.13
Nodes (35): _merge_save(), Append to the parquet, dedup on date_col, validate, write. Idempotent. Only the, _bolsai_junction_date(), _extract_dividends(), _last_completed_trading_day(), DataFrame, Timestamp, yf/_common.py — shared fetch/repair helpers behind every yfinance collector. (+27 more)

### Community 4 - "data_collection: Checkpoint"
Cohesion: 0.07
Nodes (50): python-bcb==0.3.3, collect(), Backfill prices for `tickers`, or for every candidate BolsAI knows that isn't on, collect_company_info(), collect_dividends(), collect_fundamentals(), collect_prices(), _fetch_all_companies() (+42 more)

### Community 5 - "data_collection: Validate"
Cohesion: 0.38
Nodes (13): _common(), DataFrame, validate.py — schema and sanity gate each collector runs before writing. Errors, validate_company_info(), validate_corporate_events(), validate_dividends(), validate_fundamentals(), validate_macro() (+5 more)

### Community 6 - "build_dataset: Quality Filters"
Cohesion: 0.12
Nodes (13): No-Lookahead Guarantee (Stage 2, merge_asof backward), merge.py — join prices with fundamentals (no lookahead), company info, macro ser, paths.py — paths for the dataset build. Raw paths belong to data_collection/conf, attach_filing_dates(), filter_excessive_filing_lag(), quality_filters.py — coverage and filing-lag gates, and the date each filing bec, Quarter-end + statutory CVM filing deadline., Set fundamentals_available_date to CVM's receipt date, or the statutory deadline (+5 more)

### Community 7 - "tests/data_collection: Test Pipeline Dispatch"
Cohesion: 0.09
Nodes (28): _active_tickers(), _collect(), price_universe(), Run `steps` in STAGES order. `tickers=None` means the whole known universe., Per-data-type source switch, from config.DATA_SOURCE, for every mode. Flip an en, status == 'ATIVO' tickers, optionally limited to `requested`., Tickers whose free yfinance series gets refreshed: ATIVO ones, everything alread, run() (+20 more)

### Community 8 - "portfolio: Backtest"
Cohesion: 0.15
Nodes (21): buy_and_hold_curve(), cdi_curve(), DataFrame, DatetimeIndex, Series, Timestamp, backtest.py -- portfolio backtest harness. Weights drift with prices between reb, Buy one asset (adj_close by trade_date) on its first date and hold it. (+13 more)

### Community 9 - "CLAUDE"
Cohesion: 0.08
Nodes (24): DATA_SOURCE Per-Type Source Switch (BolsAI vs yfinance), BolsAI/yfinance Dividend-Adjustment Methodology Divergence, "No test framework" testing philosophy (plain python scripts), Per-Ticker Own-History Z-Scores (*_zhist_5y), `status` Field Lookahead Trap, Fast/Data Test Group Split, Ticker Continuity & Splicing (rename/merger/keep_separate/tender), Unadjusted Splits Repair (53 corporate events) (+16 more)

### Community 10 - "tests/build_dataset: Test Merge"
Cohesion: 0.08
Nodes (38): merge_company_info(), merge_dividends(), merge_macro(), merge_prices_and_fundamentals(), `dataset_end` is the WHOLE universe's last trade_date. The status rules below as, Attach to each price row the latest fundamentals already public on that date., make_merge_batch_fn scopes the 4 merges (prices+fundamentals,     company_info,, test_make_merge_batch_fn_matches_unbatched_merge() (+30 more)

### Community 11 - "tests/build_dataset: Test Top Traded Quality"
Cohesion: 0.09
Nodes (35): check_outliers_zscore(), check_stale_prices(), main(), Golden gate: collect failures, exit(1) if any. Inspector runs first., Flag runs of >= run_len identical closes while volume > 0., Robust (median/MAD) z-score outlier flagging.      Two regimes, chosen per-colum, validate(), build_universe() (+27 more)

### Community 12 - "tests: Run All"
Cohesion: 0.13
Nodes (6): docs/ML_AGENT_ROADMAP.md, docs/ index, docs/STAGE1_DATA_COLLECTION.md, docs/STAGE2_DATASET_BUILD.md, docs/STAGE3_ML_AGENT.md, docs/TODO.md

### Community 13 - "tests/build_dataset: Test Features"
Cohesion: 0.12
Nodes (24): compute_advanced_features(), Context-aware raw metrics, no thresholds. Mutates df in place; the order below f, _advanced_features_fixture(), The only surviving earnings_yield definition (compute_advanced_features,     1/(, price_percentile_1y must not depend on rows after it -- same     no-lookahead gu, A precision-floor adj_close of exactly 0.00 must not rank as the     window's al, turnover_ratio = volume / shares_outstanding -- % of the float traded,     lives, Minimal single-ticker frame with every column compute_advanced_features touches. (+16 more)

### Community 14 - "data_collection/cvm: Ratios"
Cohesion: 0.14
Nodes (23): _apply_share_events(), build_fundamentals(), collect_fundamentals_cvm(), _price_asof(), DataFrame, Series, cvm/ratios.py — fundamentals per ticker from CVM statements and shares outstandi, (shares, effective_date, previous filing's shares) in force at each ref_date. Th (+15 more)

### Community 15 - "build_dataset: Cagr Handler"
Cohesion: 0.11
Nodes (28): _anchor_periods(), cagr_standard(), calc_annual_cagr(), fill_cagr_columns(), get_cagr_statistics(), had_negative_base(), main(), DataFrame (+20 more)

### Community 17 - "portfolio: Visualize Portfolio"
Cohesion: 0.22
Nodes (12): Figure, run_alpha_diagnostic.py -- walk-forward LightGBM alpha on the point-in-time liqu, build_dashboard(), main(), positions_over_time(), DataFrame, Path, Series (+4 more)

### Community 18 - "portfolio: Universe"
Cohesion: 0.27
Nodes (14): build_top50_membership(), filter_to_top50_universe(), main(), DataFrame, build_top50_universe.py — point-in-time top-50-by-volume universe filter.  At ea, Return the (ticker, period_id, start, end) membership table — one row     per ti, Rows of df whose (ticker, trade_date) falls in a period the ticker qualified for, ponytail: zero-fill fundamentals where has_fundamentals=0. The pair means "not r (+6 more)

### Community 19 - "data_collection/cvm: Statements"
Cohesion: 0.24
Nodes (11): build_crosswalk(), DataFrame, ticker -> cnpj, cvm_code, corporate_name, end_trading; the latest FCA wins. Cach, digits(), fetch_zip(), One CVM yearly zip (FCA/DFP/ITR/FRE); None when the year isn't published (404)., read_csv(), collect_shares() (+3 more)

### Community 20 - "portfolio: Metrics"
Cohesion: 0.18
Nodes (25): annualized_return(), deflated_sharpe_ratio(), excess_over_cdi_sharpe(), full_report(), information_ratio(), max_drawdown(), newey_west_tstat(), DataFrame (+17 more)

### Community 21 - "tests/build_dataset: Test Features (2)"
Cohesion: 0.05
Nodes (39): 0. Headline, 1. Preconditions — collection state as of 2026-07-31 09:30, 2. Reuse map — what already works unchanged, 3. The three decisions, 4.1 Paths and loaders — additive optional params, 4.2 `merge_macro_us()` — ~30 lines ✅ DONE, 4.3 `merge_company_info_us()` — ~15 lines ✅ DONE, 4.4 `compute_valuation_daily_us()` — ~30 lines, replaces `recompute_valuation_daily` ✅ DONE (+31 more)

### Community 22 - "tests/data_collection: Test Sec Fds"
Cohesion: 0.06
Nodes (57): compute_ratios(), Vendor-neutral fundamentals algebra shared by every source (CVM, yfinance, SEC t, Ratios from raw line items in full currency units (never thousands).      `r`: o, compute_us_ratios(), Row-wise compute_ratios(). `close_price_by_date`, indexed by `end`, enables the, build_cik_history(), extract_and_compute(), extract_line_items() (+49 more)

### Community 23 - "tests/data_collection: Test Sec Fundamentals"
Cohesion: 0.14
Nodes (24): build_company_fundamentals(), _derive_annual_q4(), DataFrame, NaN values below any real public filer's size, such as total_assets of 20: the u, One CIK's fundamentals across all tiers, one row per fiscal period, with     `fu, Q4 = item6's annual total minus tenq's Q1+Q2+Q3. Returns (quarters + derived Q4s, _reject_implausible_floors(), _q4_fixture() (+16 more)

### Community 24 - "tests/build_dataset: Test Features (3)"
Cohesion: 0.05
Nodes (65): approx(), _fill_advanced_feature_columns(), DataFrame, div_yield_12m must cover a true trailing calendar year (365d).      Regression t, div_yield_12m must divide each dividend by the nominal (raw "close")     price A, A split falling inside the trailing 365-day window must not distort     div_yiel, div_value_12m must be the TRAILING-12M SUM of nominal per-share     dividends --, A ticker with no dividends collected at all (dividends df has zero     rows for (+57 more)

### Community 25 - "tests/build_dataset: Test Build Us Dataset"
Cohesion: 0.09
Nodes (22): approx(), _quarterly_income(), DTB3 is quoted as an annualized %; `selic` must come out as a genuine     daily-, Same leak class BR's merge_macro guards against: selic_trend_20d must     come o, GOOD qualifies; PENNY fails the price/dollar-volume floors; SHORT fails min_rows, 176 tickers share just 59 CIKs (2026-08-01 audit) because preferreds/     ETNs/b, cik_ticker_count lets a consumer spot the shared-fundamentals cases     the univ, Steady growth_per_year%-a-year net_income/net_revenue on a quarterly     grid st (+14 more)

### Community 26 - "data_collection/cvm: Sectors"
Cohesion: 0.11
Nodes (18): cvm/company_info.py — refreshes status and sector in company_info.parquet, and a, cvm/crosswalk.py — FCA valor_mobiliario: ticker -> cnpj/cvm_code/corporate_name., cvm/delistings.py — delisting date, reason and registry status per ticker, from, cvm/filing_dates.py — the date CVM received each quarterly filing (DT_RECEB).  S, fetch_csv_url(), cvm/http.py — download with retry for CVM open data: yearly zips of semicolon-se, GET with retry for a CSV that isn't in a yearly zip. None on 404 or when retries, build_sectors() (+10 more)

### Community 27 - "tests/build_dataset: Test Repair"
Cohesion: 0.12
Nodes (27): _events_file(), _price_series(), _prices(), The audit log's factor direction is inconsistent (documented in     repair.py's, A jump matching the factor but years away from the recorded event date     (outs, A recorded event whose |ln(1/factor)| is below MIN_DETECTABLE_JUMP is     filter, No corporate_events.parquet on disk (e.g. a --mode update run that never     col, RAW_OHLC_ALSO_UNADJUSTED tickers (currently just TIMS3) need their plain     ope (+19 more)

### Community 28 - "data_collection/sec: Fds"
Cohesion: 0.12
Nodes (35): fit(), _global_trading_dates(), _label_close_dates(), predict(), _purge_embargo_mask(), DataFrame, DatetimeIndex, Series (+27 more)

### Community 29 - "tests/build_dataset: Test Cross Sectional"
Cohesion: 0.18
Nodes (21): compute_cross_sectional_features(), Sector/market-relative features: this stock against its sector peers and against, approx(), _benchmark(), _beta_fixture(), _fill_advanced_feature_columns(), DataFrame, momentum_vs_market_1m must be exactly return_1m - benchmark's own     return_1m (+13 more)

### Community 30 - "tests/build_dataset: Test Compute Features Chunked"
Cohesion: 0.11
Nodes (29): _banner(), compute_features_chunked(), _cross_sectional_features(), chunked.py — memory-bounded three-pass feature computation, shared by both build, Pass 3: wide batches + cross-sectional columns, cleaned -> output_path. Returns, Run the three passes and write output_path.      `batch_fn(batch_tickers)` retur, Pass 1: per-ticker features, batch by batch -> tmp_path (wide) and slim_path., Pass 2: market/sector-relative features, indexed by (ticker, trade_date). (+21 more)

### Community 31 - "build_dataset: Terminal Events"
Cohesion: 0.06
Nodes (47): apply_manual_overrides(), build_terminal_events(), _dead_tickers(), find_rename_candidates(), load_terminal_events(), main(), DataFrame, terminal_events.py -- realized payoff for BR tickers that die inside the built p (+39 more)

### Community 32 - "data_collection/sec: Selected Financial Data"
Cohesion: 0.14
Nodes (25): build_cik_history(), detect_unit_multiplier(), extract_years(), find_selected_financial_data_table(), _find_year_columns(), _is_caption_only_row(), _is_placeholder(), _is_spacer() (+17 more)

### Community 33 - "tests: Test Utils"
Cohesion: 0.15
Nodes (18): main(), §1 guard from docs/archive/DATA_LAYER_CORRECTNESS_PLAN.md, rewritten 2026-08-23:, Row-group batches of just `columns`. The US parquet is 5.5 GB and this     machi, run(), _stream(), main(), test_features.py -- checks the §4.4-E keep-list (src/portfolio/features.py) agai, main() (+10 more)

### Community 34 - "data_collection/sec: Tenq"
Cohesion: 0.06
Nodes (33): 1. What was actually verified (2026-07-28), 2.0 The three fundamentals tiers, compared, 2.1 The gap is smaller than it looks, and it is fillable, 2. Coverage map — the real answer to "how far back?", 3.1 EX-27 Financial Data Schedules (usably 1995–2000; 1994/2001 are thin edges), 3.2 XBRL (2009–present, with 2007–2008 comparatives for free), 3.3 Bonus: this fixes a known BR limitation, for the US side, 3.4 Filling 2001–2006: chain Item 6 "Selected Financial Data" (recommended) (+25 more)

### Community 35 - "tests/build_dataset: Test Universe Integrity"
Cohesion: 0.14
Nodes (19): company_siblings(), cvm_code -> sorted tickers of the same company (PETR3/PETR4). Anything that coun, Test P3: company_siblings() groups share classes of the same company by cvm_code, test_company_siblings(), check_no_duplicate_price_series(), check_no_price_oscillation(), check_schema_contract(), check_sibling_correlation() (+11 more)

### Community 36 - "build_dataset: Scale Features"
Cohesion: 0.11
Nodes (30): Scaler Fit Boundary Injection (iter_fit_windows), ColumnTransformer, compute_split_dates(), FitWindow, iter_fit_windows(), _manifest_fingerprint(), nan_regressions(), manifest.py — reproducibility manifest, split config and immutable dataset_v{N} (+22 more)

### Community 37 - "data_collection/sec: Crosswalk"
Cohesion: 0.11
Nodes (19): _add_history_percentiles(), _add_quarterly_trends(), _add_relative_valuation(), _add_statement_ratios(), compute_price_features(), features.py — per-ticker feature engineering (Pass 1 of compute_features_chunked, Rescale every price-linear ratio by `factor` (book_to_market inversely). Used fo, Payout, earnings quality, turnover and filing age, from the latest filing on eac (+11 more)

### Community 38 - "tests/build_dataset: Test Quality Filters"
Cohesion: 0.11
Nodes (18): When a (cnpj, quarter) pair exists in filing_dates.parquet, its real     receive, A ticker/quarter absent from the CVM register gets the statutory     deadline in, A filing can't precede its own quarter-end -- such a (data-error) row     must b, No filing_dates.parquet on disk at all -- every row gets the statutory     fallb, Rows before ORPHAN_PREFIX_TICKERS[ticker]['drop_before'] are removed;     everyt, Rows filed more than max_lag_days late are dropped; rows within the     threshol, Non-December quarter-ends get the 45-day ITR buffer; December     (annual/DFP fi, Drops quarantined tickers, tickers with zero fundamental rows, and     tickers w (+10 more)

### Community 39 - "portfolio: Artifacts"
Cohesion: 0.12
Nodes (21): append_trial_log(), _config_hash(), latest_run(), load_run(), Path, artifacts.py -- saves backtest runs, so they can be re-analyzed without retraini, Short, stable hash of the config; names the run directory., Save one run: the parameters that define it, plus any named Series/DataFrames. R (+13 more)

### Community 40 - "tests/build_dataset: Test Features (4)"
Cohesion: 0.12
Nodes (17): compute_fundamental_features(), Series, True where the row `lookback` rows back is also `lookback` quarters back in time, Runs on the fundamentals table BEFORE the asof merge.      `margin_col` feeds f_, (x - rolling median) / rolling IQR over a trailing window that includes the curr, _rolling_robust_zscore(), _within_calendar_gap(), Fundamental derived ratios: book_to_market, cash_ratio, etc.      earnings_yield (+9 more)

### Community 41 - "tests/data_collection: Test Cvm Filing Dates"
Cohesion: 0.22
Nodes (14): collect_filing_dates(), _fetch_year(), DataFrame, One year's ITR/DFP register -> (cnpj, cvm_code, reference_date, received_date)., test_cvm_filing_dates.py ========================= _fetch_year() parses one CVM, A routine quarterly re-run where nothing new has been published (every     older, Same (cnpj, cvm_code, quarter) filed twice (a restatement) -- the     market saw, _row() (+6 more)

### Community 42 - "tests/build_dataset: Test Manifest"
Cohesion: 0.12
Nodes (16): Callers that don't run the real Stage 2 filter pipeline (most tests,     ad-hoc, selic/cdi are daily-percent rates, ipca is a monthly-percent rate --     a unit, A dataset that never merged macro series must not list units for     columns tha, write_manifest(parquet_path=...) streams column_stats from disk one     column a, status is a current-day snapshot joined onto every historical row (see     merge, The 6 cross_sectional.py columns engineered from the same static,     current-da, A dataset that never joined company_info (e.g. a narrow test fixture)     must n, quality_filters.filter_tickers_with_no_fundamentals's dropped_report     must be (+8 more)

### Community 43 - "build_dataset: Manifest"
Cohesion: 0.07
Nodes (26): 0. TL;DR — the recommendation, up front, 10. When (and whether) to graduate to RL / sequence models, 11. Phased roadmap, 12. One-paragraph answer to "what is the optimal V1?", 1. Independent critique of the premise, 2. Recommended V1 architecture, 3.1 State = the cross-sectional feature panel, as-is, 3.2 Time = walk-forward, respecting `split_config.json` (+18 more)

### Community 44 - "tests/build_dataset: Test History Relative"
Cohesion: 0.22
Nodes (15): compute_history_relative_features(), Per-ticker z-scores against the company's own history (`*_zhist_5y`).      Funda, _history_relative_fixture(), Fundamentals are forward-filled ~65 daily rows/quarter -- rolling     directly o, NaN input stays NaN (no imputation); a perfectly constant window     (IQR == 0), A rename/merger splice (continuity.py::apply_ticker_continuity) runs     before, One ticker, n_quarters distinct filings (days_per_quarter daily rows     each, f, A row's zhist value must not depend on any row after it -- the same     no-looka (+7 more)

### Community 45 - "tests/data_collection: Test Sec Cover Page"
Cohesion: 0.20
Nodes (14): extract_shares_outstanding(), Timestamp, sec/cover_page.py — shares outstanding from a 10-K/10-Q cover page, for the pre-, (shares, as-of date) from the cover page, or (nan, NaT) when no template matches, _to_shares(), test_sec_cover_page.py ======================= Self-check for sec/cover_page.py', test_date_first_there_were_style(), test_extracts_aapl_sentence_style() (+6 more)

### Community 46 - "portfolio: Contrarian"
Cohesion: 0.24
Nodes (10): add_smoothed_earnings_yield(), equity_exposure(), DataFrame, DatetimeIndex, contrarian.py -- Layer 2: the "buy at the sound of cannons, sell at the sound of, CAPE-style smoothing. Point-in-time `earnings_yield` uses only the last filing,, df: the universe-restricted dataset; needs `trade_date` and `col`. The per-date, Checks for src/portfolio/contrarian.py on synthetic data. (+2 more)

### Community 47 - "data_collection: Config"
Cohesion: 0.08
Nodes (23): 1.1 The one command, 1.2 What this command does NOT do, 1.3 Why "dead" tickers vanish — three distinct tiers, 1.4 Full flow, end to end, 1.5 What builds `company_info.parquet`, 1. How the pipeline actually works, 2. The four defects, 3. The specs (write these first — all fail today) (+15 more)

### Community 48 - "tests/data_collection: Test Sec Tenq"
Cohesion: 0.18
Nodes (20): _normalize_label(), build_cik_history(), _current_quarter_items(), extract_statement(), find_statement_table(), parse_period_header(), DataFrame, Series (+12 more)

### Community 49 - "build_dataset: Build Us Dataset"
Cohesion: 0.08
Nodes (44): main(), build_ml_dataset.py — builds data/processed/ml_dataset.parquet, one row per (tic, build_universe_gate_from_files(), compute_valuation_daily_us(), _is_non_common(), _load_batch_from_disk(), main(), make_merge_batch_fn() (+36 more)

### Community 50 - "tests/build_dataset: Test Dataset Versioning"
Cohesion: 0.19
Nodes (12): nan_regressions doesn't report columns only in the new manifest (not a regressio, nan_regressions returns empty list when no column exceeds threshold., sync_dataset_version must copy scalers/ into dataset_v{N}/ too -- so an     expe, nan_regressions reports columns whose nan_pct rose by >threshold., test_content_change_creates_v2(), test_first_build_creates_v1(), test_nan_regressions_detects_increase(), test_nan_regressions_empty_when_no_increase() (+4 more)

### Community 51 - "tests/build_dataset: Test Scale Features"
Cohesion: 0.22
Nodes (12): Metadata must record the FitWindow that produced the artifact -- so a     params, status passes through the scaler untouched (not a ratio column) but     must nev, fit_scaler must depend only on rows inside the injected FitWindow, not     on an, _synthetic_dataset(), _synthetic_dataset_full_ratio_columns(), test_fit_honors_arbitrary_window(), test_nan_preserved_not_imputed(), test_ratio_columns_scaled_others_untouched() (+4 more)

### Community 52 - "tests/build_dataset: Test Manifest Drift"
Cohesion: 0.26
Nodes (12): check_market_drift(), check_us_empty_columns(), check_us_survivorship_coverage(), compare_manifests(), _latest_snapshot_manifest(), main(), Path, Market-agnostic on purpose: called for both BR and US. Gracefully     no-ops (pa (+4 more)

### Community 53 - "tests/data_collection: Validate Us Vs Vendor"
Cohesion: 0.23
Nodes (12): _av_daily(), check_internal_consistency(), check_tier_seams(), main(), _print_fund_rows(), validate_us_vs_vendor.py ========================= Cross-validates US raw parque, Compare our `end`-keyed column (raw USD) against a yfinance series (raw USD),, Recompute derived columns by hand from raw columns, same row. Currency/scale-imm (+4 more)

### Community 54 - "data_collection: Storage"
Cohesion: 0.08
Nodes (22): Client, br/macro.py — BCB SGS collector (SELIC/CDI/IPCA), free and keyless., get_text(), client.py — resilient HTTP helpers shared by all collectors.  Retries with expon, GET with retry, returning text (CSV/HTML). Separate from get_json, whose retry o, load_env(), Path, config.py — shared configuration for the data collection pipeline.  Loads .env, (+14 more)

### Community 55 - "tests/build_dataset: Test Clean"
Cohesion: 0.24
Nodes (10): clean_dataset(), clean.py — final pass: dedupe, inf->NaN, sort., A row that's byte-for-byte identical to another (every column, not     just the, Same (ticker, trade_date) but a genuinely different value elsewhere is     NOT a, Literal inf/-inf (division-by-zero in a ratio or growth rate) must     become Na, Output must be sorted (ticker, trade_date) ascending with a clean     0..n-1 ind, test_exact_duplicate_row_removed(), test_inf_replaced_with_nan_other_columns_untouched() (+2 more)

### Community 56 - "tests/data_collection: Test Client Fail Fast"
Cohesion: 0.27
Nodes (6): _FakeClient, _FakeResponse, test_client_fail_fast.py ========================= client.py's retry loops used, Always returns a retryable 500 -- exercises the retry-exhaustion path., test_no_sleep_when_out_of_retries(), test_sleeps_and_retries_when_another_attempt_remains()

### Community 57 - "data_collection/us: Pipeline"
Cohesion: 0.20
Nodes (13): main(), Log to stdout and to LOG_DIR/{prefix}-{timestamp}.log., setup_logging(), _all_tickers(), main(), pipeline.py — orchestration + CLI for US data collection, in the shape of br/pip, run(), run_company_info() (+5 more)

### Community 58 - "tests/data_collection: Test Prices Consecutive Failures"
Cohesion: 0.30
Nodes (11): _fake_price_df(), test_prices_consecutive_failures.py ===================================== Self-c, fetch_results: dict ticker -> return value for _fetch_and_shape_prices     (None, _run(), test_long_failure_streak_aborts_loudly(), test_occasional_failures_interspersed_with_successes_do_not_abort(), test_resume_mode_still_aborts_past_its_own_much_higher_threshold(), test_resume_mode_tolerates_a_streak_past_the_normal_threshold() (+3 more)

### Community 59 - "tests/build_dataset: Test Artifact Coherence"
Cohesion: 0.47
Nodes (8): check_snapshot_matches(), check_split_manifest_agree(), check_terminal_events_not_stale(), _latest_snapshot(), main(), _manifest_path(), Path, Highest data/processed/dataset_v{N}/ next to output_path, or None.      BR-only

### Community 60 - "tests/data_collection: Test Prices Collect Dividends"
Cohesion: 0.24
Nodes (6): _FakeTickerNoActivity, _FakeTickerWithDividend, test_prices_collect_dividends.py ================================== Self-check f, test_collect_dividends_false_returns_none_and_never_touches_dividend_dir(), test_collect_dividends_true_no_activity_writes_no_dividend_file(), test_collect_dividends_true_writes_dividend_file_and_reports_changed()

### Community 61 - "tests/data_collection: Validate Vs Yfinance"
Cohesion: 0.25
Nodes (10): check_internal_consistency(), main(), _print_fund_rows(), validate_vs_yfinance.py ======================= Cross-validates BolsAI raw parqu, Compare a BolsAI column against a yfinance series -- both full BRL units     sin, Recompute BolsAI's derived columns from its own raw columns, same row.     Curre, Returns False only if a real mismatch (>TOLERANCE_PCT%) is found., Returns False only on a real mismatch (>TOLERANCE_PCT% and <=200%).     Diffs >2 (+2 more)

### Community 62 - "tests/data_collection: Test Collect Delisted"
Cohesion: 0.14
Nodes (13): candidate_tickers(), _known_renamed_tickers(), main(), collect_delisted.py — BolsAI price backfill for delisted or never-collected tick, Old codes of renames/mergers in ticker_continuity.json. BolsAI serves the succes, Stock-like tickers with no price file yet: suffixes 3-8, and 11 when the crosswa, _collect_delisted(), pipeline.py — orchestration + CLI for BR data collection.  STAGES below is the o (+5 more)

### Community 63 - "tests/data_collection: Test Refresh Folded Dividends"
Cohesion: 0.22
Nodes (14): main(), refresh.py — one-command top-up for BR + US: macro, dividends, prices, fundament, The prices+dividends pass for either market (see module docstring). `price_kwarg, _refresh_br(), _refresh_prices_and_dividends(), _refresh_us(), _run_br(), _us_tickers() (+6 more)

### Community 64 - "tests/data_collection: Test Sec Company Info"
Cohesion: 0.12
Nodes (18): fundamentals_ticker_index(), Tickers with at least one row of fundamentals on disk, from parquet footers. Sta, Memory budgeting (src/build_dataset/memory.py) and the per-batch disk load that, Pass 1 now reads and derives fundamentals one ticker-batch at a time     instead, build_us_dataset resolves its final ticker list from a 2-column read     (~0.36G, The coverage filter's second argument is now a filename index rather     than th, The budget is what's free minus the reserve, with a 1.5 GB floor. Free memory is, A busier machine must get smaller batches, but never so small that the     parqu (+10 more)

### Community 65 - "tests/data_collection: Test Refresh Tail Only"
Cohesion: 0.36
Nodes (7): _prices_fetch_start(), Where to start the prices fetch from.      auto_adjust=True anchors adj_close to, test_refresh_tail_only.py ========================== Self-check for the fast-ref, test_tail_only_false_still_starts_at_earliest_yfinance_row(), test_tail_only_true_starts_after_last_stored_row(), test_thin_file_ignores_tail_only_and_falls_back_to_floor(), _write_prices_fixture()

### Community 66 - "tests/build_dataset: Test Loaders"
Cohesion: 0.22
Nodes (8): A real BRL per-share dividend is at most low tens even in extreme     cases. Reg, tickers=None (default) must keep loading everything -- only a US-scale     calle, US fundamentals files carry per-line-item filing dates and XBRL/item6/     EX-27, optimize_dtypes=False (default) must leave BR's float64 precision     untouched, test_load_dividends_drops_implausible_value_per_share(), test_load_fundamentals_drops_provenance_columns(), test_load_fundamentals_optimize_dtypes_downcasts_numeric_keeps_cik(), test_load_prices_tickers_filter_loads_only_matching_files()

### Community 67 - "scripts/inspect: Inspect All Data"
Cohesion: 0.39
Nodes (7): detect_date_column(), inspect_all(), inspect_file(), print_subtitle(), print_title(), Path, inspect_all_data.py ===================  Scans all folders inside:  data/raw/br/

### Community 68 - "tests/build_dataset: Test Unit Scale Invariants"
Cohesion: 0.09
Nodes (22): 0. What's actually disorganized (and what isn't), 10. Standalone literal-path fixes (functional, not just docstrings), 11. Notebooks (git-tracked, real literal paths in cell source), 12. Docs — cosmetic pass, not correctness-critical, 13. What does NOT need to change (verified), 14. Execution order, 15.1 Consolidate `config.py` — add the 2 missing file-level constants, 15.2 Make `build_dataset/paths.py` a re-exporter for RAW paths, not a redefiner (+14 more)

### Community 69 - "build_dataset: Build Us Dataset (2)"
Cohesion: 0.20
Nodes (15): equal_weight_fn(), Baseline: equal-weight the current universe at every rebalance., active_return_report(), print_regime_slices(), print_report(), regime_slice() of (returns - benchmark): in which regimes the strategy beats it., DataFrame, DatetimeIndex (+7 more)

### Community 70 - "data_collection/sec: Fds (2)"
Cohesion: 0.10
Nodes (20): Caveats, in both directions, GATE V, Goal, Meta-decision (honest off-ramp), Phase 0 — Ground truth (measurement only, ~½ day). GATE EVERYTHING ON THIS., Phase 1 — Make it boring; beat the honest baselines (~1–2 days), Phase 2 — Fix the signal, only if it's the binding constraint (~3–5 days), Phase 3 — Contrarian timing as a *validated overlay* (revisit Layer 2, ~1 day) (+12 more)

### Community 71 - "tests/api: Bolsai Api Validator"
Cohesion: 0.13
Nodes (20): _load(), DataFrame, Path, test_panel_integrity.py ======================= Spec: invariants that must hold, The derived return column must still match the price column it came from.      C, low <= open/close <= high on the adjusted series, within float tolerance., Every *_percentile column is a percentile. Measured: 0 out of range., BR's documented 2-decimal underflow class must be flagged, never silent.      CL (+12 more)

### Community 72 - "tests/data_collection: Test Prices Negative Cache"
Cohesion: 0.53
Nodes (5): _fake_checkpoint_store(), test_prices_negative_cache.py ============================== Self-check for coll, test_empty_runs_resets_when_coverage_confirmed_but_nothing_new(), test_empty_runs_resets_when_ticker_saves_real_rows(), test_negative_cache_skips_after_threshold_and_reprobes()

### Community 73 - "scripts/inspect: Inspect Company Info"
Cohesion: 0.60
Nodes (4): main(), print_header(), print_section(), inspect_company_info.py =======================  Inspeciona o parquet de company

### Community 74 - "data_collection/cvm: Statements (2)"
Cohesion: 0.18
Nodes (12): Every code linked to `ticker` by renames/mergers, in both directions. A split is, One cnpj's quarterly statements, with close_price and shares_outstanding, -> the, ratios_from_statements(), _ticker_family(), Test 1b (CVM-derived fundamentals): ratio math on synthetic statements + interna, Regression guard (BOLSAI_EXIT_PLAN.md, "BUG-1"): `--mode update`'s fundamentals, The FLOW analogue of the balance-sheet cliff guard above, which covers     only, _ticker_family must resolve TIMP3 and TIMS3 (real ticker_continuity.json     ren (+4 more)

### Community 75 - "data_collection/one_off: Fix Mrfg3 Adj Close"
Cohesion: 0.10
Nodes (19): §0.5 — Which market is this plan about?, §0 — Verified healthy (bounds where bugs can hide), §1 — Normalize all money to real currency units (**the headline change**), §2 — Other data-correctness bugs, 🔴 2a. 259 NaN `adj_close` rows reach the dataset unflagged, 🔴 2b. 98 of 202 in-panel deaths have no terminal event (48%) — CLOSED 2026-08-21, 🔴 2c. `ebitda_margin` is a fraction; every sibling margin is a percentage — **FIXED**, §3 — Periodicity consistency (+11 more)

### Community 76 - "tests/build_dataset: Test No Hardcoded Data Paths"
Cohesion: 0.67
Nodes (3): find_violations(), test_no_hardcoded_data_paths.py ================================ Guards the path, test_no_hardcoded_data_paths()

### Community 78 - "Requirements"
Cohesion: 0.67
Nodes (3): rich==15.0.0, stable-baselines3==2.9.0, tqdm==4.67.3

### Community 79 - "Misc"
Cohesion: 0.67
Nodes (3): DataFrame, Series, _shares_outstanding()

### Community 80 - "tests/api: Bolsai Api Macro Depth"
Cohesion: 0.11
Nodes (18): BolsAI Exit Plan, BUG-1 — yfinance BR fundamentals are wrong, and they are corrupting the live tail, BUG-2 — `cvm/ratios.py` computes valuation multiples off single-quarter earnings, BUG-3 — banks lose all flow items, because the account code is ambiguous, Corrections to the first draft, Headline, Implementation log (2026-08-19), Known shortfalls (+10 more)

### Community 81 - "tests/api: Bolsai Api Price Depth"
Cohesion: 0.11
Nodes (18): 1. What already exists (don't rebuild these), 2. Defects this investigation actually found, 2b. BR / US coverage matrix, 2c. Feature scaling is out of scope — confirmed 2026-08-16, 3. Recommended tests, 4. Smaller additions to existing files (no new file needed), 5. Deliberately not recommended, 5b. Readiness — checked 2026-08-16 (+10 more)

### Community 82 - "tests/api: Bolsai Test Cagr"
Cohesion: 0.37
Nodes (18): apply_ticker_continuity(), Splice renamed/merged tickers into their surviving series.      Event types (dat, _fund(), _map(), _prices(), Test P2: apply_ticker_continuity() splices renamed/merged tickers correctly.  Pu, test_adj_close_reconciliation(), test_adj_close_reconciliation_skips_within_tolerance() (+10 more)

### Community 85 - "data_collection/br: Stats"
Cohesion: 0.36
Nodes (7): _date_col(), main(), print_stats(), DataFrame, Path, stats.py — post-collection data audit.  Usage:     python -m src.data_collection, _stats_line()

### Community 86 - "Misc"
Cohesion: 0.12
Nodes (22): main(), diagnose_contrarian.py -- raw vs. smoothed earnings-yield signal for the contrar, load_panel(), Timestamp, panel.py -- what every portfolio driver loads first: the feature panel restricte, (truncate_end, eval_start) for a --window choice. They do different things:, (df, membership, rebalance_dates). `df` holds the model features plus `extra_col, window_bounds() (+14 more)

### Community 88 - "tests/build_dataset: Test Features (5)"
Cohesion: 0.11
Nodes (17): Combining the tiers: `sec/fundamentals.py`, Fundamentals: the four-tier waterfall, Known limitations (current, not historical), Orchestration: `src/data_collection/us/pipeline.py`, Prices, dividends, macro, company info, `sec/cover_page.py` — shares outstanding, pre-2009, `sec/crosswalk.py` — "what ticker does this CIK trade under **today**?", `sec/universe.py` — "which companies were **actually filing** in year Y?" (+9 more)

### Community 89 - "tests/build_dataset: Test Features (6)"
Cohesion: 0.18
Nodes (17): apply_limit(), available_gb(), budget_gb(), chunk_size_for(), demo(), memory.py -- decides how much RAM a build may use.  The builds run on a workstat, GiB this build may use. Floored so MIN_CHUNK stays viable: on a machine that loa, Tickers per Pass-1 batch that fit the budget, clamped to a row-group size that s (+9 more)

### Community 90 - "tests/build_dataset: Test Features (7)"
Cohesion: 0.14
Nodes (14): bpa_column(), bpp_column(), dfc_column(), dre_column(), _parse_statement_year(), cvm/statements.py — DFP/ITR DRE+BPA+BPP(+DFC) -> one wide quarterly frame per cn, One DRE row -> our column name, or None to skip. Top-level codes only (`3.NN`)., One DFC_MI row -> our column name, or None to skip. (+6 more)

### Community 91 - "tests/build_dataset: Test Features (8)"
Cohesion: 0.18
Nodes (16): _load(), DataFrame, Path, Series, test_instrument_basis.py ======================== Spec: the price and the share, No company may be worth more than the ceiling above.      This is the one check, A BR unit ticker must be valued on units, not on underlying shares.      Compare, Same 4-letter root, ON (`3`) or PN (`4`) class, present in the panel. (+8 more)

### Community 92 - "Misc"
Cohesion: 0.12
Nodes (15): 1. `f_score` and its 4 components silently treat "missing" as "bad news", 2. The `shares_outstanding` fix is committed but was never applied to the data, 3. Fundamentals scale/parse corruption in a minority of filings, 4. Ticker-class contamination — 176 tickers share 59 CIKs, 5. Stale fundamentals are unbounded — `merge_asof` has no `tolerance`, 6. Five columns are 100% NaN, 7. Line-item coverage is thinner than expected even in the XBRL era, 8. 12.89% of rows predate any possible fundamentals (+7 more)

### Community 93 - "Misc"
Cohesion: 0.12
Nodes (16): Context, Depois deste plano, Fase 0: Proteger e restaurar os dados, Fase 1: CI verde, Fase 2: Testes em pytest, Fase 3: Dataset de referência, Fase 4: Um só caminho de coleta BR, Fase 5: Modularizar sem mudar resultado (+8 more)

### Community 95 - "Misc"
Cohesion: 0.23
Nodes (14): ParquetFile, Acc, _batches(), _by_ticker(), _macro_is_us(), main(), _panel_checks(), DataFrame (+6 more)

### Community 96 - "Misc"
Cohesion: 0.29
Nodes (14): DataFrame, test_sec_tenq.py ================= Self-check for sec/tenq.py's pure logic (no n, Reproduces AAPL's real 2004-02-10 10-Q (CIK 320193, accession     0001104659-04-, _real_income_table(), test_build_cik_history_as_first_reported_dedup(), test_build_cik_history_attaches_shares_outstanding_from_cover_page(), test_build_cik_history_end_to_end(), test_build_cik_history_skips_a_filing_whose_html_crashes_pd_read_html() (+6 more)

### Community 100 - "data_collection/br: Collect Delisted"
Cohesion: 0.13
Nodes (14): 0. Corrections to the proposal's roadmap (potholes found while grounding it), 2.1 — Point-in-time liquid universe  *(proposal Phase 1 — mostly done)*, 2.2 — Forward label + feature matrix  *(prereq for 2b; fixes P7)*, 2.3 — Backtest harness + equal-weight baseline  *(proposal Phase 2a — the real foundation)*, 2.4 — Cost-aware convex optimizer  *(proposal Phase 4 — needs Σ from 2.5 and α from 2b, but the program is standalone)*, 2.5 — Risk model Σ  *(proposal Phase 3 — no new dep, P8)*, 2.6 — Forecaster (Stage A)  *(proposal Phase 2b)*, 2.6′ — Restatement sensitivity / jitter check  *(proposal Phase 0, relocated per P3)* (+6 more)

### Community 101 - "data_collection/br: Collect Delisted (2)"
Cohesion: 0.21
Nodes (13): _crosswalk_tickers(), _fundamentals_tickers(), _price_tickers(), S5. DEFECT-2: pipeline.py scopes the fundamentals stage to `active`     (ATIVO o, S6. The 2026-08-23 recollection dropped 949 price files and 230     fundamentals, S2. DEFECT-3: an ATIVO ticker with no price file is either uncollected     (the, S3. DEFECT-1b's end-to-end check: every ATIVO suffix-11 unit     (TAEE11, SANB11, S4. DEFECT-3: a panel where almost every price file is fresh is     survivor-onl (+5 more)

### Community 102 - "data_collection/br: Collectors"
Cohesion: 0.18
Nodes (10): Alpha Vantage (free tier, API key) — evaluated, not integrated, BCB SGS — Banco Central do Brasil, Sistema Gerenciador de Séries Temporais (free, keyless), BolsAI (paid, `.env` key required), Cross-references, CVM — Comissão de Valores Mobiliários (Brazil's securities regulator; free, keyless), Data Vendors: Roles, Defaults, and Known Errors/Gaps, FRED — Federal Reserve Economic Data (US; free, keyless), Not used (+2 more)

### Community 103 - "data_collection/br: Collectors (2)"
Cohesion: 0.18
Nodes (10): 0. Current state (read this first), 1. `SEC_USER_AGENT` still ships the placeholder — pothole #7, 2. `collect_fundamentals_us` has no resume — pothole #8 — ✅ DONE (checkbox was stale), 3. 100%-NaN `net_revenue` in the XBRL tier — pothole #9 — ✅ DONE 2026-07-29, 4. Survivorship bias — accepted, documented, not fixed (decision made 2026-07-29), 5. Stage 2 — `us_ml_dataset.parquet` (blocked on the running collection), 6. Lower value — do only if it starts costing something, Appendix — BR-side open items (separate track, not part of this plan) (+2 more)

### Community 104 - "data_collection/br: Collectors (3)"
Cohesion: 0.20
Nodes (9): 1. "Active" is a leakier concept than it sounds, 2. The vendors and what each is actually for, 3. Corporate actions: renames, mergers, and lookalikes are not the same fix, 4. Splits and price-scale repair, 5. Delisting isn't one outcome, and "missing" isn't the honest default, 6. Vendor mismatch: the findings that justified splitting sources by data type, 7. State that lies about the present: negative caching, 8. The single idea to keep (+1 more)

### Community 105 - "data_collection/br: Collectors (4)"
Cohesion: 0.27
Nodes (9): _check_dividends_dir(), _has_inf(), DataFrame, Path, test_br_data_quality.py ======================== Whole-universe sanity sweep ove, test_dividends_clean(), test_fundamentals_clean(), test_macro_clean() (+1 more)

### Community 106 - "data_collection/br: Collectors (5)"
Cohesion: 0.22
Nodes (8): 0. `data/` deleted by the owner (intentional), 1. `.venv` — 5.9 GB → 899 MB ✅, 2. `requirements.txt` ✅, 3. Git, 4. Working tree, Cleanup Audit — 2026-11-19, Done, Not done — would lose something or rewrite shared history

### Community 107 - "data_collection/br: Collectors (6)"
Cohesion: 0.22
Nodes (8): Data Layer Organization Plan, §O1 — 🔴 Lift the vendor-neutral code out of `yf_collectors.py` (**do this first**), §O2 — Make BR and US readable the same way, §O3 — Split and dedupe inside `src/data_collection/`, §O4 — Why Stage 2 and Stage 3 are deliberately untouched, §O5 — Test conventions, §O6 — Documentation structure, Sequencing

### Community 108 - "data_collection/br: Collectors (7)"
Cohesion: 0.31
Nodes (8): _has_inf(), DataFrame, test_us_data_quality.py ======================== Whole-universe sanity sweep ove, The four SEC reference tables in data/raw/us/sec/, swept by nothing     before 2, test_fundamentals_clean(), test_macro_clean(), test_prices_clean(), test_sec_artifacts_clean()

### Community 109 - "data_collection/br: Cvm Statements"
Cohesion: 0.29
Nodes (6): Already tracked elsewhere — cross-referenced, not duplicated here, Data Layer Follow-Up Findings, Fundamentals coverage, New finding (surfaced 2026-08-21 verifying the above, not part of the original six), Price / `adj_close` data quality, Shares outstanding / splits

### Community 110 - "data_collection/br: Pipeline"
Cohesion: 0.29
Nodes (6): Already-known, already-accepted (no new action), Bottom line, Data Verification — 2026-08-22, New observation (informational, zero current impact), Root cause: `ml_dataset.parquet` is 3 commits stale, yfinance fundamentals: USD-denominated data mislabeled as BRL (ADR-linked tickers)

### Community 111 - "data_collection/br: Stats (2)"
Cohesion: 0.29
Nodes (6): 1. BR: the FCA crosswalk cannot be repaired (dead end, verified), 2. BR: terminal-event labels (implemented), 3. US: survivorship coverage is now a manifest field (measurement only), 4. Not doing (dead ends and deliberate scope cuts), Survivorship-Bias Audit & Remediation — 2026-08-15, Verification

### Community 112 - "data_collection/br: Stats (3)"
Cohesion: 0.38
Nodes (6): _price_df(), DataFrame, test_validate_price_jump.py ============================ Regression guard for va, Raw OHLC held flat (never implausible); adj_high/adj_low bracket     adj_close p, test_implausible_jump_triggers_warning(), test_normal_series_has_no_jump_warning()

### Community 113 - "data_collection/br: Stats (4)"
Cohesion: 0.33
Nodes (5): Names and conventions, NaN policy, Point-in-time, Splits, renames, deaths, Stage 2: dataset build

### Community 114 - "data_collection/cvm: Init"
Cohesion: 0.33
Nodes (5): BR, BR source gotchas, Stage 1: data collection, US (SEC) gotchas, yfinance gotchas

### Community 116 - "data_collection: Init"
Cohesion: 0.53
Nodes (5): test_merge_save_new_rows_only.py ================================= _merge_save m, _row(), test_bad_row_in_new_batch_still_blocks(), test_bracket_check_tolerates_float_noise(), test_old_bad_row_does_not_block_new_good_row()

### Community 117 - "data_collection/one_off: Init"
Cohesion: 0.40
Nodes (5): collect_fundamentals_us(), Build and save fundamentals for each ticker. Skips, and logs, tickers with no CI, run_fundamentals(), test_collect_fundamentals_us_logs_validation_warnings(), test_skip_existing_resumes_past_already_collected_tickers()

### Community 124 - "Misc"
Cohesion: 0.40
Nodes (5): Gate for SEC fundamentals (keyed on `end`, no `ticker` column). Row anomalies on, validate_us_fundamentals(), test_validate_us_fundamentals_warns_on_identity_violations(), test_validate_us_fundamentals_warns_on_impossible_values(), test_validate_us_fundamentals_warns_on_period_schema_issues()

### Community 125 - "Misc"
Cohesion: 0.28
Nodes (8): make_alpha_weighted_fn(), Equal-weight the top `top_frac` by predicted alpha, keeping a held name while it, test_run_alpha_diagnostic.py -- checks for run_alpha_diagnostic.make_alpha_weigh, The universe is a set, so its order changes per process: ties must not follow it, window_bounds (plan Phase V.0c) against a fabricated split_config.json --     mo, test_run_alpha_diagnostic(), test_tied_predictions_do_not_depend_on_universe_order(), test_window_bounds()

### Community 126 - "Misc"
Cohesion: 0.40
Nodes (5): merge_company_info_us(), Series, Join ticker -> sic/sic_description/sector. BR's sibling fill, crosswalk fallback, Map a numeric SIC code to its coarse division name; NaN/unmatched -> NaN., sic_to_sector()

### Community 132 - "load_statements"
Cohesion: 0.40
Nodes (5): load_statements(), DataFrame, All cached years as one row per cnpj+reference_date. Q4 flow = annual − (Q1+Q2+Q, Statement values from CVM vs BolsAI's, same ticker+quarter., test_cross_source_vs_bolsai()

## Ambiguous Edges - Review These
- `collectors.py` → `python-bcb==0.3.3`  [AMBIGUOUS]
  requirements.txt · relation: conceptually_related_to
- `"No test framework" testing philosophy (plain python scripts)` → `pytest==8.3.4`  [AMBIGUOUS]
  requirements.txt · relation: conceptually_related_to

## Knowledge Gaps
- **324 isolated node(s):** `1.1 The one command`, `1.5 What builds `company_info.parquet``, `1.2 What this command does NOT do`, `1.3 Why "dead" tickers vanish — three distinct tiers`, `1.4 Full flow, end to end` (+319 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **22 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What is the exact relationship between `collectors.py` and `python-bcb==0.3.3`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **What is the exact relationship between `"No test framework" testing philosophy (plain python scripts)` and `pytest==8.3.4`?**
  _Edge tagged AMBIGUOUS (relation: conceptually_related_to) - confidence is low._
- **Why does `compute_price_features()` connect `data_collection/sec: Crosswalk` to `tests/build_dataset: Test Features (3)`, `build_dataset: Build Us Dataset`, `tests/build_dataset: Test Compute Features Chunked`?**
  _High betweenness centrality (0.042) - this node is a cross-community bridge._
- **Why does `compute_fundamental_features()` connect `tests/build_dataset: Test Features (4)` to `tests/build_dataset: Test Features (3)`, `build_dataset: Build Us Dataset`, `tests/data_collection: Test Sec Company Info`, `data_collection/sec: Crosswalk`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._
- **Why does `merge_prices_and_fundamentals()` connect `tests/build_dataset: Test Merge` to `tests/build_dataset: Test Build Us Dataset`, `data_collection/sec: Crosswalk`, `build_dataset: Quality Filters`?**
  _High betweenness centrality (0.019) - this node is a cross-community bridge._
- **Are the 19 inferred relationships involving `print_check()` (e.g. with `main()` and `test_company_siblings()`) actually correct?**
  _`print_check()` has 19 INFERRED edges - model-reasoned connections that need verification._
- **What connects `1.1 The one command`, `1.5 What builds `company_info.parquet``, `1.2 What this command does NOT do` to the rest of the system?**
  _324 weakly-connected nodes found - possible documentation gaps or missing edges._