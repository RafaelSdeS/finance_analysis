# docs/ index

**live** = has open items (new ones go to `NEXT_STEPS.md` only). **reference** = describes how things work now. **backlog** = ideas, not scheduled.

| Doc | Status | What it's for |
|---|---|---|
| `NEXT_STEPS.md` | live | **start here:** everything still open, in priority order (Portuguese) |
| `US_DATASET_BUILD_PLAN.md` | reference | design of the US dataset build; never run end to end on the full universe |
| `PORTFOLIO_IMPROVEMENT_PLAN.md` | live | Stage 3 research log. **Read its STOP banner first** |
| `DATA_VENDORS_OVERVIEW.md` | reference | each vendor's role, limits and known errors |
| `DATA_COLLECTION_LEARNINGS.md` | reference | concepts and lessons to read before re-collecting |
| `US_COLLECTOR_ARCHITECTURE.md` | reference | how the US collector works |
| `FEATURE_IDEAS.md` | backlog | candidate Stage 2 features |

`archive/` holds finished plans and dated audits. The latest is `MAINTAINABILITY_PLAN.md` (2026-12-25: bugs, reproducibility gaps
and cleanup). They are kept for their reasoning and are not updated: commands,
paths and some cited docs in them no longer exist (git history has them). Live docs may also mention
`tests/run_all.py`, which became `pytest`.
