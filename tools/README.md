# Tooling Guide

This directory contains both supported workflow entry points and historical
experiment scripts from the leaderboard campaign. Prefer the scripts in the
tables below for reproducible runs; many `build_v*.py`, `diag_*.py`, and sweep
helpers are preserved for audit but encode one-off experiments.

## Supported Workflows

| Workflow | Entry point | Inputs | Primary outputs |
| --- | --- | --- | --- |
| Final public-best submission | `python tools/build_gbdt_board.py` | Cached held-out dumps in `logs/` plus board score arrays in `outputs/scores/` | `outputs/submissions/v51_bw60_pr4970.csv` and neighboring sweep variants |
| Report signal experiments | `python tools/run_experiments.py` | Seed-0 held-out dumps and `outputs/scores/n2v_paper_emb.npy` | Console metrics, optional JSON/Markdown via `--out` |
| Full report batch | `python tools/run_all_experiments.py --out outputs/experiments/full_run.md` | Same caches as `run_experiments.py` | One Markdown report with logs and JSON payload |
| Report figures | `python tools/make_report_figures.py` | Logged/tabled experiment results in the repository | PNG files in `paper_report/figures/` |
| Node2vec paper embeddings | `python tools/node2vec_embed.py --out outputs/scores/n2v_paper_emb.npy` | Paper citation graph from `src.data.load_raw()` | Paper embedding matrix and held-out diagnostics |
| Pair-centric CNS-GNN held-out dumps | `python tools/eval_cnsgnn.py --dump <name>` | Raw data and optional model flags | `logs/<name>.npz` with `sel`, `tst`, `sel_y`, `tst_y` |
| Full-board CNS-GNN scoring | `python tools/predict_cnsgnn.py --name <name>` | Raw data and optional model flags | `outputs/scores/<name>.npy`, submission CSV, optional per-seed dump |
| Kaggle submission upload | `python tools/kaggle_submit.py -c <competition> -f <file.csv> -m "message"` | Kaggle API credentials in the active environment | A Kaggle submission upload |

## Final Submission Builder

`build_gbdt_board.py` is the canonical final board workflow. It:

1. loads the seed-0 held-out train/select/test split through
   `tools.eval_fusion_holdout.three_way_split`;
2. trains a `HistGradientBoostingClassifier` on held-out signal columns;
3. rebuilds the same signal columns for `raw.test_refs`;
4. emits blend-weight and positive-rate variants.

The public-best file is `outputs/submissions/v51_bw60_pr4970.csv`:

```text
score = 0.6 * rank(GBDT) + 0.4 * rank(linear anchor)
positive rate = 0.4970
public Macro-F1 = 0.96460
```

Required caches are listed in the root `README.md`. The script expects all board
score arrays to be aligned to `raw.test_refs` order, and all held-out `.npz`
dumps to share the same select/test pair order and labels.

## Report Experiments

Use `run_experiments.py` for focused experiments:

```bash
python tools/run_experiments.py --list-signals
python tools/run_experiments.py --exp custom --only base pool n2v_max --fusion linear
python tools/run_experiments.py --exp e1 --fusion blend --blend-w 0.5
python tools/run_experiments.py --exp all --out outputs/experiments/reproduce.md
```

Signal switches are validated against the source-defined list:

```text
base, pool, n2v_mean, n2v_max, content_mean, content_max,
overlap, coauthor, cociteauthor, nc, is_cold
```

The default split seed is `0`. For any other split seed, the base and pool dumps
must be regenerated with matching suffixes such as `logs/d13_pure_hold_s1.npz`;
the script raises an error instead of silently reusing misaligned seed-0 dumps.

Use `run_all_experiments.py` when rebuilding the whole report experiment batch.
It constructs the held-out context once, runs the main table, ablations,
connector/cold-warm analyses, feature importance, and sensitivity sweeps, then
writes Markdown plus JSON.

## Training and Score Generation

`run.py` remains the thin CLI for early reusable model paths:

```bash
python run.py baseline --name feature_sim
python run.py hgnn --epochs 100 --target-pos-rate 0.4952
python run.py ensemble --models hgnn feature_sim graph_heuristic --method greedy
python run.py stack --models hgnn feature_sim graph_heuristic --learner hgb
```

For the final pair-centric CNS-GNN family, use the dedicated scripts:

```bash
# Held-out dump used by report/fusion tooling.
python tools/eval_cnsgnn.py --coauthor --cociteauthor --ens-seeds 0 1 2 --dump cns_variant

# Full-board score cache. Add --save-seed-scores when a later pool/blend needs
# individual seed scores.
python tools/predict_cnsgnn.py --coauthor --cociteauthor --ens-seeds 0 1 2 --name cns_variant
```

`tools/node2vec_embed.py` builds the reusable paper embedding axis from the
undirected paper-citation graph. The final builder consumes the embedding matrix
directly and recomputes author-profile cosine features for held-out and board
pairs.

## Legacy Scripts

Files named `build_v*.py`, `p*_*.sh`, `*_ruler.py`, `diag_*.py`, and many
single-purpose blend helpers document the path to the final leaderboard result.
Treat them as audit artifacts unless a current doc or source comment names them
as part of a supported workflow. Before reusing one, inspect its hard-coded cache
paths and positive-rate assumptions.
