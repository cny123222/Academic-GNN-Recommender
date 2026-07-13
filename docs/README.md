# Documentation Index

Use the root `README.md` as the canonical project entry point. The files in this
directory collect narrower engineering notes that are too detailed for the root
overview.

## Operational docs

- `ARTIFACTS.md` - contract for generated `logs/`, `outputs/scores/`, and
  `outputs/submissions/` artifacts used by v51 reproduction and report
  experiments.
- `paper_review_2026-06-12.md` - historical literature and experiment strategy
  note from the leaderboard push.

## Related docs outside `docs/`

- `tools/README.md` - map of runnable script entry points.
- `data/file_descriptions.md` - input file schema and loader checks.
- `paper_report/README.md` - ACM report build instructions.
- `slides/README.md` - Slidev deck build instructions.
- `experiments.md` - chronological experiment ledger; useful for exact historical
  variant flags that are not part of the stable public workflow.

Historical planning files such as `HANDOFF.md`, `PLAN_NEXT.md`,
`PLAN_DAY12.md`, and `FINAL_SUMMARY.md` may contain stale leaderboard state.
Prefer the root `README.md` and the focused docs above for current workflows.
