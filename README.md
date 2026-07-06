# Academic-GNN-Recommender

CAPER, short for **Connectivity-Aware Pair-Centric Evidence Fusion for Academic
Paper Recommendation**, is the final SJTU CS3319 Kaggle solution for academic
paper recommendation. The task is binary author-paper link prediction over a
heterogeneous graph of authors, papers, coauthor links, citation links, and
provided 512-dimensional paper text features.

Final public leaderboard result: **Macro-F1 0.96460** with
`v51_bw60_pr4970.csv`.

## What Is In This Repo

- `src/`: reusable data loading, metrics, baseline, model, training, prediction,
  and ensembling code.
- `tools/`: experiment and submission scripts. The final public submission is
  built by `tools/build_gbdt_board.py`.
- `data/`: course-provided input files. `feature.pkl` is tracked with Git LFS.
- `outputs/submissions/v51_bw60_pr4970.csv`: exact final public-best submission
  artifact, kept for audit and bit-for-bit comparison.
- `paper_report/`: ACM-style report source, generated result figures, tables,
  and compiled `main.pdf`.
- `slides/`: Slidev presentation.
- `experiments.md` and `outputs/experiments/`: experiment logs used to build the
  report.

Older handoff and planning files are historical notes only; use this README as
the canonical entry point.

## Environment

Python 3.10 with a CUDA-enabled PyTorch build was used for the final runs.

```bash
conda env create -f environment.yml
conda activate ds-gnn

# If you do not use the conda file, install a CUDA-matched torch first:
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# Pull the course-provided paper features when cloning from scratch.
git lfs install
git lfs pull
```

Sanity check:

```bash
python -m src.data
```

Notes:

- Training and scoring code is written for Python 3.10. The Kaggle CLI
  workaround in `tools/kaggle_submit.py` uses a separate Python >= 3.11
  environment because of upstream Google package requirements.
- Device selection defaults to CUDA, then MPS, then CPU via `src/config.py`.
  Expensive GNN and node2vec runs were intended for GPU execution.

## Reproduce The Public-Best Submission

The final submission combines four signal paths:

- pair-centric CNS-GNN base ensemble,
- node2vec/DeepWalk MAX similarity over the citation graph,
- node2vec feature-fusion self-supervised GNN pool,
- pair-level connectivity/content features fused by a GBDT meta-stacker.

The exact public-best CSV is versioned at:

```text
outputs/submissions/v51_bw60_pr4970.csv
```

Use the committed CSV for audit-only reproduction. To re-run the final blend,
populate the cached artifact inputs below and run `tools/build_gbdt_board.py`.
The script does not train those inputs; it trains only the final GBDT
meta-stacker on held-out dumps, applies it to board pairs, and emits the final
blend/positive-rate sweep.

### Reproduction tiers

| Tier | What it verifies | Required work |
| --- | --- | --- |
| Audit-only | The exact public-best predictions are present in git | Compare against `outputs/submissions/v51_bw60_pr4970.csv` |
| Re-blend | Final GBDT/linear fusion and submission writer | Provide the cached `.npz`/`.npy` artifacts below, then run `python tools/build_gbdt_board.py` |
| Report experiments | Held-out CAPER ablations and figures | Provide seed-matched held-out dumps, then run `tools/run_experiments.py` / `tools/run_all_experiments.py` |
| Full retrain | Regenerate neural score artifacts | Run GPU training scripts such as `tools/eval_cnsgnn.py`, `tools/predict_cnsgnn.py`, and `tools/node2vec_embed.py`; some historical board base scores are cached artifacts rather than outputs of `build_gbdt_board.py` |

### Cached artifacts for final re-blend

These files are intentionally not all tracked in git (`logs/*.npz` and
`outputs/scores/auto_*.npy` are ignored), so a fresh clone will need them copied
from a prior run or regenerated with the matching script/configuration.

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

| Artifact | Used as | How to regenerate or source |
| --- | --- | --- |
| `logs/d13_pure_hold.npz` | Held-out base member | `tools/eval_cnsgnn.py --dump d13_pure_hold` with the d13 CNS-GNN configuration documented in `PLAN_NEXT.md` |
| `logs/cns_warm.npz` | Held-out base member | `tools/eval_cnsgnn.py --dump cns_warm` from the warm/full-graph CNS-GNN run |
| `logs/n2vAB_{n2v,meta,drop}.npz` | Held-out SSL pool members | `tools/eval_cnsgnn.py --dump <name>` runs for the three node2vec/SSL variants |
| `outputs/scores/n2v_paper_emb.npy` | Citation-graph node2vec embedding | `python tools/node2vec_embed.py --out outputs/scores/n2v_paper_emb.npy` |
| `outputs/scores/auto_d13_aggressive_pool.npy` | Board base score | Historical cached board score; read directly by final blend scripts and ignored by the `auto_*.npy` gitignore rule |
| `outputs/scores/v45_n2vfeat_{crossview,meta,drop}.npy` | Board SSL pool scores | `tools/predict_cnsgnn.py --n2v-emb outputs/scores/n2v_paper_emb.npy ...` Phase A/B board runs for each SSL variant |

Then run:

```bash
python tools/build_gbdt_board.py
```

Expected final output:

```text
outputs/submissions/v51_bw60_pr4970.csv
```

The script also emits neighboring blend-weight and positive-rate variants used
in the final public sweep. The winning setting is:

```text
score = 0.6 * rank(GBDT) + 0.4 * rank(linear anchor)
positive rate = 0.4970
public Macro-F1 = 0.96460
```

The board-side linear anchor in `tools/build_gbdt_board.py` is:

```text
linear anchor = 0.55 * (0.8 * rank(d13_aggressive) + 0.2 * rank(n2v_max))
              + 0.45 * rank(ssl_pool)
```

Important constraints:

- `build_gbdt_board.py` rank-transforms every score axis to reduce scale skew
  before blending.
- Its held-out training proxy is not identical to the board application path:
  held-out base = `0.5 * (d13_pure_hold + cns_warm)`, while board base =
  `auto_d13_aggressive_pool.npy`. Connector counts also use the held-out train
  graph for GBDT fitting and full `train_refs` for board scoring.
- The final public sweep includes older `0.4952` positive-rate variants, but
  the best committed submission is `v51_bw60_pr4970.csv` with positive rate
  `0.4970`.
- Missing cached artifacts fail immediately through `np.load(...)`; this is
  expected and means the re-blend tier has not been prepared.

## Evaluation Guide

Several validation paths coexist because the project evolved from baselines to
the final CAPER board stack. Pick the path that matches the question:

| Path | Entry point | Split / negatives | Use for |
| --- | --- | --- | --- |
| Baseline/dev CLI | `run.py baseline`, `run.py hgnn`, `run.py lightgcn`, `run.py ensemble`, `run.py stack` | `src.splits.make_split`; per-author validation with configurable hard negatives | Early model development and cached-score ensembling |
| Test-matched structural validation | `tools/build_val_random.py` and older `tools/build_*` scripts | Random negatives matched to the board distribution | Historical structural blend tuning |
| CAPER report protocol | `tools/run_experiments.py`, `tools/run_all_experiments.py` | Per-author train/select/test = 80/10/10, seed 0; select/test use one random negative per positive | Main report tables, ablations, sensitivity sweeps |
| Final board build | `tools/build_gbdt_board.py` | Fits GBDT on held-out select+test dumps, then applies to `raw.test_refs` | Producing final submission CSV variants |
| Board-faithful diagnostics | `tools/ruler_faithful.py` and related `*_ruler.py` scripts | Diagnostic subsets; connectivity definitions vary by script | Cold/warm and connector-regime analysis, not final threshold selection |

Common pitfalls:

- Held-out dumps are split-seed-tied. `tools/run_experiments.py --seed N` looks
  for `logs/<name>_s<N>.npz` when `N != 0`; do not reuse seed-0 dumps for other
  split seeds.
- `NegativeSampler` ordering matters when reconstructing labels from dumps.
  Prefer the existing experiment scripts over ad hoc reconstruction.
- Historical docs such as `HANDOFF.md` and `PLAN_NEXT.md` contain useful command
  fragments but also stale leaderboard status. Treat this README as canonical.
- Batch scripts in `logs/*.sh` may contain machine-specific absolute paths; check
  them before re-running.

## Reproduce Report Experiments

Held-out experiments use a per-author train/select/test split and reuse cached
held-out model dumps for expensive GNN paths. The protocol is documented in
detail in `paper_report/REPORT_TODO.md`; the short version is:

- split: per-author 80/10/10 with seed 0; authors with fewer than three
  positives remain in train only,
- negatives: one random negative per positive for select/test, neg-ratio 2 for
  training,
- primary metric: Macro-F1 with the threshold chosen on select and reported on
  test,
- reused signals: base = `0.5 * (d13_pure_hold + cns_warm)`, pool =
  mean rank of `n2vAB_{n2v,meta,drop}`.

```bash
python tools/run_experiments.py --list-signals
python tools/run_experiments.py --exp all --out outputs/experiments/reproduce.md
```

For the full batch used by the report:

```bash
python tools/run_all_experiments.py --out outputs/experiments/full_run.md
```

The main report figures are generated from logged results by:

```bash
python tools/make_report_figures.py
```

The paper can be rebuilt with:

```bash
cd paper_report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

## Tool Entry Points

| Tool | Purpose | Notes |
| --- | --- | --- |
| `run.py` | Thin CLI for baselines, HGNN, LightGCN, score ensembling, and stacking | Good for reusable `src/` model paths; not the final CAPER board recipe |
| `tools/eval_cnsgnn.py` | Honest held-out CNS-GNN evaluation and `logs/*.npz` dump creation | Main source for held-out neural artifacts consumed by report and final blend scripts |
| `tools/predict_cnsgnn.py` | Two-phase CNS-GNN board submission/score builder | Phase A selects epoch and positive rate on held-out refs; Phase B retrains on all train refs and scores board pairs |
| `tools/node2vec_embed.py` | Citation-graph DeepWalk/node2vec embedding builder | Uses simple `--flag value` parsing; default output is `outputs/scores/n2v_paper_emb.npy` |
| `tools/build_gbdt_board.py` | Final CAPER GBDT + linear-anchor board fusion | Hardcoded cached inputs; emits `v51_*` CSV and score variants |
| `tools/run_experiments.py` | Report ablations, signal switches, and sensitivity sweeps | Use `--list-signals` before custom experiments |
| `tools/make_report_figures.py` | Regenerate report figures from logged experiment outputs | Run before rebuilding `paper_report/main.tex` after experiment updates |
| `tools/kaggle_submit.py` | Upload workaround for Kaggle submissions | Requires local Kaggle token outside the repo |

## AI-Generated Content Notice

AI assistance was used for parts of the report writing, repository
documentation, and architecture figure drafting. All such content has been
manually reviewed by the project authors. See `AI_GENERATED_CONTENT.md` and
`paper_report/figures/README.md` for the explicit annotation of AI-assisted and
programmatically generated artifacts.
