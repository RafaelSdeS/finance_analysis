# CLAUDE.md

Brazilian-equity (BR) and US-equity dataset pipeline for ML and portfolio research. Three stages:

1. **Collect** (`src/data_collection/`): raw prices, fundamentals, dividends and macro, one parquet per ticker.
2. **Build** (`src/build_dataset/`): merge without lookahead, derive features, write one ML-ready parquet.
3. **Portfolio** (`src/portfolio/`): BR-only research (LightGBM alpha, risk model, optimizer, backtest). Not a
   shipped strategy: it does not beat equal-weight net of cost.

BR is production. US code is done and validated on 500 tickers, but its raw data is not on disk and
needs a full re-collection.

Each stage has its own `CLAUDE.md` with its module map and the gotchas that will bite again. Read it before
changing code there: [collection](src/data_collection/CLAUDE.md), [build](src/build_dataset/CLAUDE.md),
[portfolio](src/portfolio/CLAUDE.md).

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
cp .env.example .env      # optional: BOLSAI_API_KEY (paid, delisted BR prices only), SEC_USER_AGENT (US)
```

Always run from the project root with `.venv/bin/python`. The system Python has other versions of cvxpy,
lightgbm and lxml. Commands below write `python` for short.

## Commands

```bash
# 1. Collect
python -m src.data_collection.br.pipeline --mode full_scale   # everything; paid delisted step only if a key is set
python -m src.data_collection.br.pipeline --mode update       # incremental
python -m src.data_collection.br.pipeline --mode full_scale --dry-run
python -m src.data_collection.br.pipeline --mode update --steps filing_dates company_info
python -m src.data_collection.refresh --market br             # faster top-up: tail-only prices, parallel
python -m src.data_collection.us.pipeline                     # US; --steps, --tickers and --dry-run work too

# 2. Build
python -m src.build_dataset.build_ml_dataset     # data/processed/ml_dataset.parquet + terminal_events.parquet
python -m src.build_dataset.build_us_dataset     # data/processed/us_ml_dataset.parquet
python -m src.build_dataset.manifest A.manifest.json B.manifest.json   # which columns differ between two builds

# 3. Portfolio
python -m src.portfolio.run_baseline             # equal-weight, BOVA11 and CDI
python -m src.portfolio.run_alpha_diagnostic     # alpha only: rank-IC and naive sort
python -m src.portfolio.run_full_backtest        # alpha, risk and optimizer against the baselines
python -m src.portfolio.diagnose_contrarian      # exposure overlay, no training
python -m src.portfolio.reanalyze                # re-score a saved run
python -m src.portfolio.visualize_portfolio      # Plotly dashboard
python -m src.portfolio.plot_tree                # one LightGBM tree; needs the system `dot`

# Tools
python src/build_dataset/cagr_handler.py --ticker PETR4
python scripts/inspect/inspect_ticker.py --ticker VALE3
python src/visualizations/financial_view.py      # live yfinance
```

**Memory:** both builds size their batches from the memory that is free, and cap themselves with
`RLIMIT_DATA` so an overrun raises `MemoryError` instead of waking the OOM killer. `BUILD_MEM_RESERVE_GB`
leaves more for other programs, `BUILD_MEM_BUDGET_GB` sets the budget, `BUILD_MEM_NO_RLIMIT=1` drops the cap.
Run one heavy job at a time (build, backtest, data tests).

## Tests

```bash
python -m pytest                                              # all; tests skip when their data is missing
python -m pytest --ignore=tests/test_data_scripts.py          # skips the slow full-dataset scripts
python -m pytest -m live                                      # vendor cross-checks (network)
ruff check .
```

- CI runs ruff and pytest without data. Data tests only run locally.
- `tests/test_data_scripts.py` runs every `test_*.py` that has a `main()` instead of test functions, so each
  still works alone with its full report.
- New tests: `test_*` functions with bare `assert`. Never return a count: pytest ignores it.
- **Refactors must not change the dataset.** Unit tests have missed real merge bugs before. Build before and
  after, then compare the two manifests: they hold a hash of every column. The build is deterministic.

## Rules that hold everywhere

- **No lookahead.** Fundamentals join on the real filing date (`fundamentals_available_date`), never on the
  fiscal date. `status` and `sector` are today's snapshot on every historical row; never train on
  `manifest.LOOKAHEAD_TAINTED_COLS`.
- **Units:** every monetary value is a full currency unit (BRL, USD), never thousands. Checked by
  `tests/build_dataset/test_unit_scale_invariants.py`.
- **NaN beats a wrong number.** A value that cannot be trusted is masked and flagged, never filled silently.
- Feature engineering belongs in Stage 2, not downstream.
- Never hardcode a train or test date: windows come from `split_config.json` through `manifest.iter_fit_windows()`. The BR
  boundaries are frozen in `src/build_dataset/frozen_split.json`; a rebuild must not move them.
- **Every result says where it came from.** Manifests, saved backtests and `data/raw/<market>/collections.jsonl` record the
  commit (with `-dirty` for uncommitted code), package versions and inputs (`src/provenance.py`).
- Paths are absolute, built from `Path(__file__)`.

## Data on disk

Nothing under `data/` is versioned.

| Path | Content | If lost |
|---|---|---|
| `data/raw/br/` | 1,301 price and 586 fundamentals files, dividends, macro, CVM cache | Free sources rebuild most of it. **Delisted prices need paid BolsAI calls**, so keep a backup |
| `data/raw/us/` | empty today | Free re-collection (yfinance, SEC, FRED) |
| `data/processed/` | datasets, manifests, `split_config.json`, `dataset_v{N}/` snapshots | Rebuild |
| `artifacts/` | logs, checkpoints, backtest runs, `trials.csv` | Backtest history is not rebuildable |

- BR data on disk was refreshed on 2026-12-23: prices to 2026-12-22, fundamentals to 2026-09-30. The dataset starts in
  2010; raw prices go back to 2000. Backup: `~/backups/finance_br_raw_2026-12-23.tar.gz`.
- Two repairs ran on top of it on 2026-12-25: dividends paid before a split, and fundamentals of companies whose year doesn't
  end in December. The files they replaced are in `~/backups/finance_br_dividends_2026-12-25.tar.gz` and
  `~/backups/finance_br_fundamentals_2026-12-25.tar.gz`.
- With data on disk, 12 tests fail because of known data defects. `docs/NEXT_STEPS.md` lists them.
- Last versioned copy: tag `data-br-2026-08-26` (`git restore --source=data-br-2026-08-26 -- data/raw/br`), prices to
  2026-08-24. It holds every delisted ticker's history.
- Delete `artifacts/checkpoints/` together with the raw files it describes. A stale checkpoint makes the
  collector fetch only the tail and write a truncated file without an error.
- A missing file means "not collected", not "zero". `has_dividends` records this in the dataset.
- `src/data_collection/br/ticker_continuity.json` (renames and mergers) is curated by hand and versioned as code.

## Docs and branches

- `docs/NEXT_STEPS.md` is the list of open work, in priority order. `docs/README.md` indexes the docs. `docs/archive/` holds finished plans and dated audits.
- `main` is stable. `ml_agent`, `diagnosis` and other remote branches are retired RL work: do not reuse them.
- `graphify-out/` is a knowledge graph of the repo. For "how does X work" or "what calls Y", try
  `graphify query "<question>"` first. Refresh it with `/graphify . --update`.
