# Tools Runbook

This directory contains both the final CAPER reproduction scripts and many
campaign-era experiments. Prefer the entry points below for reproducible work;
treat versioned `build_v*.py`, `diag_*.py`, `check_*.py`, `tune_*.py`, and
one-off sweep scripts as historical unless another current doc names them.

Run commands from the repository root so relative paths such as `data/`,
`logs/`, and `outputs/` resolve correctly.

## Final submission workflow

Use `tools/build_gbdt_board.py` to rebuild the final public-best submission from
cached score artifacts:

```bash
python tools/build_gbdt_board.py
```

The script:

1. loads raw graph data through `src.data.load_raw()`;
2. trains a `HistGradientBoostingClassifier` on the seed-0 held-out
   select+test dump features;
3. applies the same feature construction to Kaggle board pairs;
4. rank-blends the GBDT score with the linear anchor; and
5. writes submission CSVs and score files through `src.predict`.

The best public artifact is already tracked at:

```text
outputs/submissions/v51_bw60_pr4970.csv
```

The corresponding final formula in `tools/build_gbdt_board.py` is:

```text
score = 0.60 * rank(GBDT) + 0.40 * rank(linear anchor)
positive rate = 0.4970
public Macro-F1 = 0.96460
```

The script also emits neighboring blend-weight and positive-rate variants for
audit. Its initial 0.4952 sweep is exploratory; the public-best row is
`v51_bw60_pr4970`.

## Cached artifact contract

`tools/build_gbdt_board.py` and the report experiment runners assume expensive
GNN and node2vec scores have already been dumped. These files are ignored by
default, so a clean clone contains the final CSV but not the intermediate caches.

Required for final submission rebuild:

```text
logs/d13_pure_hold.npz
logs/cns_warm.npz
logs/n2vAB_n2v.npz
logs/n2vAB_meta.npz
logs/n2vAB_drop.npz
outputs/scores/n2v_paper_emb.npy
outputs/scores/auto_d13_aggressive_pool.npy
outputs/scores/v45_n2vfeat_crossview.npy
outputs/scores/v45_n2vfeat_meta.npy
outputs/scores/v45_n2vfeat_drop.npy
```

Constraints:

- The held-out `.npz` dumps are tied to split seed `0`.
- For non-zero split seeds, regenerate matching `logs/<name>_s<seed>.npz`
  files before running held-out experiments. Reusing seed-0 dumps silently
  misaligns scores and labels.
- Board features intentionally differ from held-out features in two places:
  held-out `base` is `d13_pure + cns_warm`, while board `base` is
  `auto_d13_aggressive_pool`; held-out connector dictionaries use held-out
  training positives, while board dictionaries use all known training refs.
  Features are rank-transformed to reduce transfer scale skew.
- `outputs/` and most `logs/*.npz` files are ignored in `.gitignore`; keep cache
  provenance in experiment notes when sharing results.

## Report experiment workflows

Use `tools/run_experiments.py` for targeted held-out experiments:

```bash
python tools/run_experiments.py --list-signals
python tools/run_experiments.py --exp e1
python tools/run_experiments.py --exp custom --disable pool n2v_max --fusion linear
python tools/run_experiments.py --exp all --out outputs/experiments/run.md
```

Important options:

- `--exp`: `custom`, `e1`, `e2`, `e3`, `e4`, `e6`, `e8`, or `all`.
- `--fusion`: `linear`, `gbdt`, or `blend`.
- `--blend-w`: GBDT rank weight in `(1 - blend_w) * linear + blend_w * GBDT`.
- `--only`, `--enable`, `--disable`: select signal pathways by name.
- `--seed`: split seed. Seed `0` is the only valid default unless matching
  cache dumps exist for another seed.

Use `tools/run_all_experiments.py` for the full report batch:

```bash
python tools/run_all_experiments.py --out outputs/experiments/full_run.md
```

It builds the seed-0 context once, then runs the main table, ablations,
connectivity/cold-warm analyses, feature importance, and sensitivity sweeps.
Individual experiment failures are caught so the batch can continue.

## Signal names used by the report runner

`tools/run_experiments.py --list-signals` prints the current list. As of this
branch, the GBDT sees enabled columns in this order:

```text
base, pool, n2v_mean, n2v_max, content_mean, content_max,
overlap, coauthor, cociteauthor, nc, is_cold
```

The linear anchor uses only:

```text
base: 0.44
n2v_max: 0.11
pool: 0.45
```

Those weights correspond to the code expression
`0.55 * (0.8 * base + 0.2 * n2v_max) + 0.45 * pool`.

## Figure generation

Use `tools/make_report_figures.py` after the report experiment outputs have been
reviewed:

```bash
python tools/make_report_figures.py
```

The script writes PNGs under `paper_report/figures/`. It does not parse the
experiment logs at runtime; the plotted values are encoded in the script from
`outputs/experiments/full_run.md`, external baseline logs, and `experiments.md`.
Update those constants deliberately when rerunning or changing report numbers.

## Troubleshooting

- **`FileNotFoundError` for `logs/*.npz` or `outputs/scores/*.npy`**: restore the
  cached artifacts or regenerate them with the corresponding model/evaluation
  scripts before rebuilding final submissions or report experiments.
- **Valid-looking metrics for non-zero seeds**: check that each held-out dump
  has a matching `_s<seed>` suffix. Equal split lengths can hide label/score
  misalignment.
- **CUDA availability changes**: the final scripts choose `cuda` when
  `torch.cuda.is_available()` is true and otherwise fall back to CPU. CPU runs
  are useful for smoke tests but can be slow for embedding similarity features.
- **Unexpected output churn**: `outputs/` is ignored except for the final
  public-best CSV. Keep regenerated submissions and score files out of docs-only
  commits unless the artifact itself is the intended change.
