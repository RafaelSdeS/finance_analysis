# Stage 2: dataset build

One row per (ticker, trade_date). The US build reuses the BR price, dividend, cross-sectional and cleaning code and
adds only what differs (`docs/US_DATASET_BUILD_PLAN.md`).

```
prices ─ 2010 floor ─ orphan prefixes ─ repair_unadjusted_splits ─ ticker_continuity ──┐
fundamentals ─ features, CAGR backfill ─ attach_filing_dates ─ filing-lag filter ──────┤
company_info, macro, dividends ────────────────────────────────────────────────────────┤
                                                                                       ▼
          chunked.py: pass 1 merge + per-ticker features │ pass 2 cross-sectional │ pass 3 clean + write
                                                                                       ▼
                         ml_dataset.parquet, manifest, split_config, dataset_v{N}/, terminal_events
```

| File | Purpose |
|---|---|
| `build_ml_dataset.py`, `build_us_dataset.py` | BR and US entrypoints |
| `chunked.py` | `compute_features_chunked()`: the three memory-bounded passes |
| `console.py` | the section header every step prints |
| `memory.py` | batch size from free memory, process cap, `reclaim()` |
| `loaders.py`, `paths.py` | input readers, path constants |
| `repair.py` | rescales `adj_*` where the vendor never applied a split |
| `continuity.py` | splices renamed and merged tickers |
| `quality_filters.py` | quarantine list, coverage and filing-lag gates |
| `merge.py` | as-of merges of fundamentals, company info, macro and dividends |
| `features.py` | per-ticker features: technicals, ratios, trends, `*_zhist_5y` |
| `cross_sectional.py` | sector- and market-relative features; needs the whole universe at once |
| `cagr_handler.py` | CAGR backfill; as a script, prints one ticker |
| `clean.py`, `manifest.py` | final dedupe and inf-to-NaN; manifest, split config, snapshots |
| `terminal_events.py` | realized payoff of tickers that die inside the panel |
| `build_top50_universe.py` | point-in-time liquid universe, quarterly |

## Point-in-time

- Merges use `merge_asof(direction="backward")` on CVM's real receipt date (`DT_RECEB`). Percentiles and z-scores use
  rolling windows, never global ranks.
- `days_since_fundamental` counts from the filing date, not from the fiscal quarter-end.
- **Known gap:** fundamental *values* may be the latest restatement, not what was first filed.
- `sector` is a static join like `status`. Dropping both is not enough: eight columns derive from `sector`
  (`*_zscore_sector`, `div_yield_sector_percentile`, `momentum_vs_sector_*`). `LOOKAHEAD_TAINTED_COLS` lists them all.

- `traded_amount` ranks the liquid universe, so any error in it that depends on later events is lookahead. It is
  `close * volume` for Yahoo rows.
- **The BR panel starts in 2010** (`quality_filters.BR_PRICE_FLOOR`). Earlier prices mix two bases, because B3 quoted many
  stocks per lot of 1,000, and that fakes 100x daily moves. The cut comes before any feature, so `drawdown` is
  measured from the peak since 2010, 1-year windows fill during 2010 and 5-year ones by 2015. Raw files keep the full history.

## Splits, renames, deaths

- A missing `filing_dates.parquet` or `corporate_events.parquet` stops the build. Without them it would use legal deadlines
  (lookahead) or leave fake split returns in.
- **Order matters:** splits are repaired under each company's original name, then renamed legs are spliced.
- Split repair divides `adj_*` prices by the factor and multiplies `volume_adjusted`; raw `close` and `volume` stay as
  traded. **Don't add a "is this split real?" persistence guard**: it was tried three times and always rejected genuine
  events of illiquid tickers.
- Continuity types: `rename` splices and drops the old code; `merger` scales the old leg by the exchange ratio, volume
  inversely, and drops its fundamentals; `keep_separate` leaves both; `tender` does not splice. A missing map is an error.
- Terminal payoff: bankruptcy and liquidation pay 0, everything else pays the last `adj_close`. Most BR deaths are
  acquisitions at a premium. `find_rename_candidates()` lists renames missing from the map; add them by hand.
- Never recompute `adj_close` from the dividends table. The vendor's adjustment includes events the table lacks.
- Non-positive `adj_close` (2-decimal underflow in deep history) is masked before `log()` and flagged in
  `adj_close_precision_degraded`. It cannot be repaired.
- BOVA11 is the market series for `beta_1y` and `momentum_vs_market_*`, not the mean of surviving tickers.

## Names and conventions

- `_qoq` is a real quarter-over-quarter change and only applies to point-in-time inputs. One lag of a trailing-12-month
  value is a year-over-year change of a single quarter, hence `*_yoy_1q`. `*_trend_4q` is the slow counterpart; keep both.
- `*_zhist_5y` compares a company with its own past 5 years. It is causal, so it needs no train/test split.
- Valuation ratios are re-anchored to each day's close. A mid-quarter split skews them until the next filing.
- `n_quarters_available` is NaN before the first filing. It used to hold the number of quarters still to come.
- `payout_ratio` and `dividend_coverage_ratio` use trailing-12-month dividends, not the latest payment.
- Sector means include the ticker itself and count only non-NaN peers.

## NaN policy

- **Structural** (warm-up, before the first filing): trimmed by a global start date.
- **Informative** (CAGR undefined): flagged by `cagr_*_defined` and `n_quarters_available`, never filled.
- **Error:** may only appear as a prefix of a ticker's history (`test_final_dataset.py` checks this).
- **Extreme ratios** from near-zero denominators stay as they are. Trees don't mind; a linear model needs clipping.
- Filings received more than 180 days after quarter-end are dropped (about 0.9% of rows).
