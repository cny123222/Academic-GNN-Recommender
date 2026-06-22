# CAPER Reproduction Runbook

This runbook covers the code paths that rebuild the final CAPER submission and
the held-out report experiments. It is intended for maintainers who already have
the course data and cached model-score artifacts available locally.

## Scope

- Final public-best submission builder: `tools/build_gbdt_board.py`
- Report experiment driver: `tools/run_experiments.py`
- Full report batch wrapper: `tools/run_all_experiments.py`
- Shared data, split, score, and submission helpers:
  `src/data.py`, `src/splits.py`, `src/predict.py`, and `src/config.py`

The checked-in artifact `outputs/submissions/v51_bw60_pr4970.csv` is the exact
public-best CSV. Most intermediate score dumps are not versioned.

## Data and Graph Loading

`src.config.resolve_data_dir()` loads data from `./data` first, then from the
Kaggle input path used by the original competition environment. `src.data.load_raw()`
expects these files:

| File | Used as |
| --- | --- |
| `paper_file_ann.txt` | directed paper-paper citation edges |
| `bipartite_train_ann.txt` | known positive author-paper references |
| `bipartite_test_ann.txt` | board author-paper pairs to predict |
| `author_file_ann.txt` | author-author coauthor edges |
| `feature.pkl` | `[num_papers, 512]` paper content features |

`src.data.build_hetero_data()` builds a PyG `HeteroData` graph with author and
paper nodes. Author-paper reference edges are exposed in both directions
(`author,ref,paper` and `paper,beref,author`); citation and coauthor edges are
made undirected by adding reverse edges. Pass held-out-free `ref_edges` when
building validation graphs so validation positives do not leak into message
passing.

Sanity check a fresh environment with:

```bash
python -m src.data
```

## Cached Artifact Contract

The final builders assume the expensive models have already dumped scores.

| Path | Required by | Meaning |
| --- | --- | --- |
| `logs/d13_pure_hold.npz` | report + board builder | held-out CNS-GNN base scores |
| `logs/cns_warm.npz` | report + board builder | held-out warm CNS-GNN scores |
| `logs/n2vAB_n2v.npz` | report + board builder | held-out SSL cross-view/member scores |
| `logs/n2vAB_meta.npz` | report + board builder | held-out SSL meta scores |
| `logs/n2vAB_drop.npz` | report + board builder | held-out SSL dropout scores |
| `outputs/scores/n2v_paper_emb.npy` | report + board builder | node2vec paper embeddings |
| `outputs/scores/auto_d13_aggressive_pool.npy` | board builder | board CNS-GNN base scores |
| `outputs/scores/v45_n2vfeat_crossview.npy` | board builder | board SSL cross-view scores |
| `outputs/scores/v45_n2vfeat_meta.npy` | board builder | board SSL meta scores |
| `outputs/scores/v45_n2vfeat_drop.npy` | board builder | board SSL dropout scores |

Held-out `.npz` files store per-seed `sel` and `tst` score arrays. The report
driver mean-ranks across the seed dimension. Board `.npy` files must be aligned
with `raw.test_refs`; `src.predict.write_submission()` writes `Index,Predicted`
rows in that same order.

## Held-Out Report Experiments

`tools/run_experiments.py` rebuilds cheap signal columns and fuses cached scores
without retraining. It uses `tools.eval_fusion_holdout.three_way_split()`:

- per-author train/select/test positive split;
- authors with fewer than three positives remain entirely in train;
- select and test positives are excluded from the train graph;
- select/test negatives are random negatives from `src.splits.NegativeSampler`,
  filtered against all known positives.

List the available signal switches:

```bash
python tools/run_experiments.py --list-signals
```

Run one custom experiment:

```bash
python tools/run_experiments.py \
  --exp custom \
  --fusion blend \
  --blend-w 0.5 \
  --out outputs/experiments/custom.md
```

Run the report experiment set:

```bash
python tools/run_experiments.py --exp all --out outputs/experiments/reproduce.md
```

The `--out` extension controls the format: `.md` writes console output plus JSON;
other extensions write JSON only. `tools/run_all_experiments.py` wraps the same
context build and runs the main table, ablations, regime analysis, and
sensitivity checks in one process.

### Signal Columns

The canonical signal order is defined in `tools/run_experiments.py`:

```text
base, pool, n2v_mean, n2v_max, content_mean, content_max,
overlap, coauthor, cociteauthor, nc, is_cold
```

`linear` fusion uses a rank blend over `base`, `n2v_max`, and `pool`.
`gbdt` trains `HistGradientBoostingClassifier` on the enabled columns.
`blend` combines rank-normalized linear and GBDT scores:

```text
final = (1 - blend_w) * rank(linear) + blend_w * rank(gbdt)
```

## Final Board Submission

After the cached artifacts above exist, rebuild the final sweep with:

```bash
python tools/build_gbdt_board.py
```

This script has no CLI flags. It trains the GBDT meta-stacker on the seed-0
held-out select+test pairs, applies the same feature construction to
`raw.test_refs`, saves continuous board scores through `src.predict.save_scores()`,
and writes CSVs through `src.predict.write_submission()`.

The public-best setting emitted by the script is:

```text
score = 0.6 * rank(GBDT) + 0.4 * rank(linear anchor)
positive rate = 0.4970
output = outputs/submissions/v51_bw60_pr4970.csv
public Macro-F1 = 0.96460
```

The script also emits neighboring blend-weight and positive-rate variants for
auditability. Positive-rate calibration uses `threshold_for_pos_rate`; changing
the target rate changes the number of positive predictions even when the ranking
is unchanged.

## Troubleshooting and Pitfalls

- **Missing `feature.pkl`**: the file is tracked with Git LFS. Pull LFS assets
  before running loaders if `python -m src.data` fails on the feature file.
- **Missing score caches**: clean clones only contain the final public-best CSV.
  Generate or copy the `logs/*.npz` and `outputs/scores/*.npy` files listed
  above before running the final builders.
- **Split-seed mismatch**: held-out dumps are tied to their split seed. For
  `--seed` values other than `0`, `tools/run_experiments.py` expects matching
  names such as `logs/d13_pure_hold_s1.npz` and fails rather than reusing
  misaligned seed-0 labels.
- **CUDA vs CPU**: the final and report builders use CUDA automatically when
  PyTorch sees it. To force CPU for debugging, run with `CUDA_VISIBLE_DEVICES=""`.
- **Do not reorder board pairs**: submission rows are indexed by position in
  `bipartite_test_ann.txt`. Any score array consumed by `write_submission()` must
  be in that order.
- **Validation is not the leaderboard**: held-out experiments use random
  negatives and seed-0 cached model dumps as a transfer proxy. Treat test-oracle
  thresholds in reports as diagnostics, not deployable thresholds.
