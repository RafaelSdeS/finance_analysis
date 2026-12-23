# docs/ index

**live** = has open items. **reference** = describes how things work now. **backlog** = ideas, not scheduled.

| Doc | Status | What it's for |
|---|---|---|
| `NEXT_STEPS.md` | live | **start here:** everything still open, in priority order (Portuguese) |
| `BR_DATA_RECONSTRUCTION_PLAN.md` | live | recovering delisted BR tickers; open: CNPJ harvest (paid), CVM dividends, renames |
| `DATA_INTEGRITY_TEST_PLAN.md` | live | data-quality test coverage; US golden gate still open |
| `US_EQUITIES_EXPANSION_PLAN.md` | live | US collection; full-universe scale-up open |
| `US_DATASET_BUILD_PLAN.md` | live | US dataset build; never run end to end on the full universe |
| `US_COLLECTOR_FIX_PLAN.md` | live | US collector bug list; a few policy items open |
| `PORTFOLIO_IMPROVEMENT_PLAN.md` | live | Stage 3 research log. **Read its STOP banner first** |
| `DATA_VENDORS_OVERVIEW.md` | reference | each vendor's role, limits and known errors |
| `DATA_COLLECTION_LEARNINGS.md` | reference | concepts and lessons to read before re-collecting |
| `US_COLLECTOR_ARCHITECTURE.md` | reference | how the US collector works |
| `FEATURE_IDEAS.md` | backlog | candidate Stage 2 features |

`archive/` holds finished plans and dated audits. They are kept for their reasoning and are not updated: commands,
paths and some cited docs in them no longer exist (git history has them). Live docs may also mention
`tests/run_all.py`, which became `pytest`.
