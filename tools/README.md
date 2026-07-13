# Tools Entry Points

`tools/` contains both stable workflow scripts and many historical experiment
variants. Prefer the entry points below for reproduction, reporting, and
submission work; use `experiments.md` and `logs/*.sh` only when you need the
exact flags for a past leaderboard attempt.

Run commands from the repository root unless a script says otherwise.

## Reproduction and submission

| Script | Purpose | Primary outputs |
| --- | --- | --- |
| `build_gbdt_board.py` | Build the final CAPER/v51 GBDT + linear-anchor board sweep from cached held-out and board artifacts. | `outputs/submissions/v51_*.csv`, `outputs/scores/v51_*.npy` |
| `node2vec_embed.py` | Train paper-citation node2vec/DeepWalk embeddings and score node2vec axes. | `outputs/scores/n2v_paper_emb.npy` |
| `predict_cnsgnn.py` | Train CNS-GNN variants on all training refs, score board pairs, and write submissions/scores. | `outputs/scores/<name>.npy`, `outputs/submissions/<name>.csv` |
| `eval_cnsgnn.py` | Run honest per-author held-out evaluation for CNS-GNN variants. | optional `logs/<dump>.npz` |
| `eval_fusion_holdout.py` | Run held-out evaluation for fusion GNN variants; can also deploy a held-out-selected model to board pairs. | optional `logs/<dump>.npz`, `outputs/scores/<board-name>.npy` |
| `kaggle_submit.py` | Submit a CSV with a fixed `Content-Length` PUT to avoid the kaggle CLI chunked-upload hang. | Kaggle submission |

Example final build once caches exist:

```bash
python tools/build_gbdt_board.py
```

Example Kaggle upload:

```bash
python tools/kaggle_submit.py \
  -c cs-3319-02-project-2-recommendation-systems-2026-spring \
  -f outputs/submissions/v51_bw60_pr4970.csv \
  -m "v51_bw60_pr4970"
```

`kaggle_submit.py` uses `KaggleApi().authenticate()`, so credentials must be in
the location expected by the Kaggle package for the active Python environment.

## Report experiments and figures

| Script | Purpose | Primary outputs |
| --- | --- | --- |
| `run_experiments.py` | Recompute held-out signal columns from cached dumps and run selected report experiments. | console output or `--out` JSON/Markdown |
| `run_all_experiments.py` | Run the full report batch in one process, reusing the held-out context. | `outputs/experiments/full_run.md` |
| `make_report_figures.py` | Generate ACM report figures from curated experiment results. | `paper_report/figures/*.png` |

Useful commands:

```bash
python tools/run_experiments.py --list-signals
python tools/run_experiments.py --exp all --out outputs/experiments/reproduce.md
python tools/run_all_experiments.py --out outputs/experiments/full_run.md
python tools/make_report_figures.py
```

## Score fusion and versioned builders

Scripts named `build_v*.py`, `pool_v*.py`, `combine_ens.py`,
`weighted_pool.py`, and related `*_blend.py` files are leaderboard-era blend
builders. They usually assume specific cached `.npy` score files in
`outputs/scores/` and emit one or more submissions. Treat these as reproducible
history, not the canonical entry point; `build_gbdt_board.py` is the final
public-best builder.

## Diagnostics and tuning

Scripts with prefixes such as `diag_`, `check_`, `verify_`, `validate_`,
`tune_`, `ruler_`, `cold_`, and `region_` are analysis tools used to explain
specific model failures or tune leaderboard variants. Most read cached held-out
dumps under `logs/` and do not retrain a full model.

Common examples:

- `ruler_faithful.py` validates board-faithful score behavior using
  `logs/cns_warm.npz`.
- `where_is_headroom.py` and `diag_error_buckets.py` inspect error regimes.
- `validate_n2v_d13.py` and `check_semknn_board.py` compare candidate signal
  axes against existing score caches.

## Historical shell recipes

The `logs/*.sh` files are run recipes from the leaderboard push. Several contain
machine-specific `cd /root/Academic-GNN-Recommender` lines. If you reuse one,
edit the `cd` line or run the Python command from the repository root.

Generated `logs/*.npz` files are ignored by git; keep a local note of any dump
names you create if a later builder depends on them.
