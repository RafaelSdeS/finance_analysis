# Finance Analysis: Brazilian-Equity Dataset Pipeline

A data pipeline for Brazilian equities (+ a US-equity expansion in progress): collect raw
prices/fundamentals/macro data, then build a single ML-ready parquet with derived features
(technical, fundamental, macro), no lookahead bias. On top of that, `src/portfolio/` is an
active, BR-only portfolio-construction research effort (LightGBM alpha forecaster + risk model
+ cost-aware optimizer, evaluated through a walk-forward backtest) — not a shipped strategy; see
`src/portfolio/CLAUDE.md` for its current status.

## Pipeline

Three stages: collect → build dataset → (research) portfolio construction.

### Stage 1: Raw Data Collection

Sources are free and need no key: yfinance (prices, dividends), CVM (fundamentals, registry) and BCB (macro).
BolsAI is paid and only used for the prices of delisted companies.

```bash
# Full history; resumes from checkpoints
python -m src.data_collection.br.pipeline --mode full_scale

# Incremental refresh
python -m src.data_collection.br.pipeline --mode update
```

### Stage 2: Build ML Dataset

Merges prices + quarterly fundamentals + company metadata into a single machine-learning-ready parquet:
```bash
python -m src.build_dataset.build_ml_dataset
```
Output: `data/processed/ml_dataset.parquet` (about 1.59M rows from 2010 on, 172 columns)

### Stage 3: Portfolio Construction (active research, BR only)

```bash
python -m src.portfolio.run_baseline          # equal-weight + BOVA11 + 100%-CDI baselines
python -m src.portfolio.run_full_backtest      # full alpha -> risk model -> optimizer pipeline
```
See `src/portfolio/CLAUDE.md` for the research status before citing any number from a run.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock
cp .env.example .env          # optional: BOLSAI_API_KEY (paid, delisted prices), SEC_USER_AGENT (US)
```

## Tests

```bash
python -m pytest              # tests that need data skip when it is missing
ruff check .
```

## Current Data

Nothing under `data/` is versioned; a fresh clone starts with Stage 1.

- **BR:** 1,301 price files (delisted companies included), 586 fundamentals files and macro series. Last refresh
  2026-12-23. Tag `data-br-2026-08-26` keeps an earlier copy, with prices to 2026-08-24.
- **US:** code validated on 500 tickers; the raw data needs a new collection (yfinance, SEC EDGAR, FRED).

## Visualization

Standalone Plotly chart: BBAS3 nominal price vs inflation-adjusted vs SELIC comparison.
```bash
python src/visualizations/financial_view.py
```

## See Also

- `CLAUDE.md` — development guide (run commands, architecture, caveats)
- `docs/NEXT_STEPS.md` — open work, in priority order
- `docs/README.md` — docs index
