# Generated Artifact Contract

This repository keeps source data and the final public-best submission under
version control, but most model scores and held-out dumps are generated locally.
This page documents the file contracts used by the final CAPER/v51 workflow and
the report experiments.

## Source data

`src.config.resolve_data_dir()` loads data from `./data` when present, otherwise
from the Kaggle competition input path:

```text
/kaggle/input/competitions/cs-3319-02-project-2-recommendation-systems-2026-spring
```

`src.data.load_raw()` expects these files:

| Path | Meaning |
| --- | --- |
| `data/paper_file_ann.txt` | directed paper-paper citation edges |
| `data/bipartite_train_ann.txt` | known positive author-paper references |
| `data/bipartite_test_ann.txt` | author-paper board pairs, in submission order |
| `data/author_file_ann.txt` | author-author coauthor edges |
| `data/feature.pkl` | 512-dimensional paper features; tracked with Git LFS |

Run `python -m src.data` after setup. It loads all raw files, builds the
heterogeneous graph, and prints counts plus metadata.

## Generated directories

| Directory | Contract | Git status |
| --- | --- | --- |
| `logs/*.npz` | held-out select/test dumps or per-seed board scores | ignored |
| `outputs/scores/*.npy` | continuous board scores aligned to `raw.test_refs` | ignored |
| `outputs/experiments/` | report experiment logs and markdown summaries | mostly tracked when curated |
| `outputs/submissions/*.csv` | Kaggle-ready `Index,Predicted` files | ignored except `v51_bw60_pr4970.csv` |
| `outputs/checkpoints/` | training checkpoints | ignored |

`src.predict.save_scores(name, scores)` writes `outputs/scores/<name>.npy`.
`src.predict.write_submission(predicted, name)` writes
`outputs/submissions/<name>.csv` with the required `Index,Predicted` columns.

## v51 public-best artifact chain

The final builder is `tools/build_gbdt_board.py`. It trains a
`HistGradientBoostingClassifier` on seed-0 held-out signal columns, applies the
same feature construction to board pairs, and emits the v51 sweep. The public
best is:

```text
outputs/submissions/v51_bw60_pr4970.csv
score = 0.6 * rank(GBDT) + 0.4 * rank(linear anchor)
positive rate = 0.4970
public Macro-F1 = 0.96460
```

Required inputs:

| Artifact | Consumer | Contract |
| --- | --- | --- |
| `outputs/scores/n2v_paper_emb.npy` | `tools/build_gbdt_board.py`, `tools/run_experiments.py` | paper embedding matrix used for node2vec mean/MAX similarity axes |
| `logs/d13_pure_hold.npz` | `tools/build_gbdt_board.py`, `tools/run_experiments.py` | held-out CNS-GNN base scores; arrays `sel`, `tst` with one row per seed |
| `logs/cns_warm.npz` | same | held-out CNS warm/base proxy scores; arrays `sel`, `tst` |
| `logs/n2vAB_n2v.npz` | same | held-out self-supervised pool member scores |
| `logs/n2vAB_meta.npz` | same | held-out self-supervised pool member scores |
| `logs/n2vAB_drop.npz` | same | held-out self-supervised pool member scores |
| `outputs/scores/auto_d13_aggressive_pool.npy` | `tools/build_gbdt_board.py` | board score vector for the d13 aggressive CNS-GNN base |
| `outputs/scores/v45_n2vfeat_crossview.npy` | same | board score vector for a node2vec-feature CNS-GNN pool member |
| `outputs/scores/v45_n2vfeat_meta.npy` | same | board score vector for a node2vec-feature CNS-GNN pool member |
| `outputs/scores/v45_n2vfeat_drop.npy` | same | board score vector for a node2vec-feature CNS-GNN pool member |

The held-out `.npz` files are tied to `--split-seed 0`. Do not reuse them with a
different split seed; `tools/run_experiments.py` intentionally errors if a
non-zero seed lacks matching dumps because the array lengths can still match
while labels are silently misaligned.

## Artifact formats

### Board score `.npy`

Board score files are one-dimensional float arrays in exactly the order of
`raw.test_refs` / `data/bipartite_test_ann.txt`. They are continuous scores, not
binary predictions. The final thresholding happens in builder scripts through
`src.metrics.threshold_for_pos_rate`.

Typical producers:

```bash
python tools/node2vec_embed.py
python tools/predict_cnsgnn.py ... --name <score-name>
python tools/eval_fusion_holdout.py ... --board-name <score-name>
```

Use the exact historical flags from `experiments.md` or the relevant `logs/*.sh`
recipe when regenerating a leaderboard artifact for audit.

### Held-out `.npz`

Held-out dump files are NumPy archives with at least:

```text
sel      # shape: (num_seeds, num_select_pairs)
tst      # shape: (num_seeds, num_test_pairs)
sel_y    # select labels, when written by the producer
tst_y    # test labels, when written by the producer
```

The select/test pairs come from `tools.eval_fusion_holdout.three_way_split()`: a
per-author disjoint train/select/test split. The message-passing graph is built
from the train portion only, so held-out positives do not leak into training.

Typical producers:

```bash
python tools/eval_cnsgnn.py ... --dump <dump-name>
python tools/eval_fusion_holdout.py ... --dump <dump-name>
```

## Report experiment outputs

`tools/run_experiments.py` reuses the seed-0 held-out dumps above, recomputes
cheap structural and similarity columns, and reports held-out Macro-F1 for the
enabled signal set.

```bash
python tools/run_experiments.py --list-signals
python tools/run_experiments.py --exp all --out outputs/experiments/reproduce.md
```

`tools/run_all_experiments.py` builds the same context once and runs the report
batch. It records failures per experiment instead of aborting the whole run:

```bash
python tools/run_all_experiments.py --out outputs/experiments/full_run.md
```

`tools/make_report_figures.py` writes ACM figures to `paper_report/figures/`.
Its constants are sourced from `outputs/experiments/full_run.md` and the
external-baseline logs under `outputs/experiments/`.

## Common pitfalls

- Run commands from the repository root. Many historical scripts assume relative
  paths such as `logs/<name>.npz` and `outputs/scores/<name>.npy`.
- Pull Git LFS data before running loaders; `data/feature.pkl` must be the real
  pickle file, not an LFS pointer.
- Keep held-out and board artifacts separate. `.npz` dumps train/evaluate local
  meta-stackers; `.npy` board scores feed submission builders.
- Preserve test-pair order. Any board score vector must align to
  `data/bipartite_test_ann.txt`.
- Use matching split seeds for held-out comparisons. Seed-0 dumps are valid only
  with the seed-0 per-author split.
