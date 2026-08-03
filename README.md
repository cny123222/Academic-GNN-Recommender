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
- `FINAL_SUMMARY.md`: detailed Chinese project summary and final pipeline notes.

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
```

Sanity check:

```bash
python -m src.data
```

## Pipeline Architecture

CAPER is implemented as a score-fusion pipeline rather than a single monolithic
model.

- Pair-centric CNS-GNN: `tools/eval_cnsgnn.py` defines `CNSGNN`, the connector
  builders, and the held-out dump path used by report experiments.
  `tools/predict_cnsgnn.py` wraps the same encoder for Phase-A/Phase-B full-board
  submission training.
- Similarity and pool signals: node2vec paper embeddings are read from
  `outputs/scores/n2v_paper_emb.npy`; self-supervised pool members are stored as
  score arrays under `outputs/scores/v45_n2vfeat_*.npy` and held-out dumps under
  `logs/n2vAB_*.npz`.
- Meta-stacking: `tools/run_experiments.py` rebuilds report-time signal columns
  from cached held-out dumps, while `tools/build_gbdt_board.py` trains the final
  GBDT meta-stacker and applies it to Kaggle board pairs.
- Comparison GNNs: `src/models/{lightgcn,hgnn,magnn}.py` are external or
  ablation baselines. They are evaluated by `tools/eval_baselines.py`; they are
  not the deployed CAPER encoder.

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

To regenerate it from cached score artifacts, place or generate the following
files:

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

## Reproduce Report Experiments

Held-out experiments use a per-author train/select/test split and reuse cached
held-out model dumps for expensive GNN paths. The split protocol is implemented
by `tools/eval_fusion_holdout.py::three_way_split`:

- positives are split per author into train/select/test, with authors that have
  fewer than three positives kept entirely in train;
- select and test each get one random negative per positive from
  `src.splits.NegativeSampler`;
- thresholds are chosen on select and reported on the untouched test split.

The report runner expects these cached artifacts:

| Artifact | Used for | Producer / notes |
| --- | --- | --- |
| `logs/d13_pure_hold.npz` | CNS-GNN base held-out scores | `tools/eval_cnsgnn.py --dump d13_pure_hold` |
| `logs/cns_warm.npz` | CNS-GNN warm variant | `tools/eval_cnsgnn.py --dump cns_warm` |
| `logs/n2vAB_n2v.npz` | node2vec feature-fusion pool member | config-specific `tools/eval_cnsgnn.py --dump n2vAB_n2v` run |
| `logs/n2vAB_meta.npz` | meta-network SSL pool member | config-specific `tools/eval_cnsgnn.py --dump n2vAB_meta` run |
| `logs/n2vAB_drop.npz` | dropout SSL pool member | config-specific `tools/eval_cnsgnn.py --dump n2vAB_drop` run |
| `outputs/scores/n2v_paper_emb.npy` | node2vec similarity axes | `tools/node2vec_embed.py` |

Each `logs/*.npz` dump must contain `sel`, `tst`, `sel_y`, and `tst_y`; score
arrays are shaped as `(num_ensemble_seeds, num_pairs)`. These dumps are tied to
the split seed. For `tools/run_experiments.py --seed N`, regenerate matching
`logs/<name>_s<N>.npz` files with `--split-seed N`; reusing seed-0 dumps for a
different split silently misaligns scores and labels.

```bash
python tools/run_experiments.py --list-signals
python tools/run_experiments.py --exp all --out outputs/experiments/reproduce.md
python tools/run_experiments.py --exp custom --disable pool n2v_max --fusion linear
```

For the full batch used by the report:

```bash
python tools/run_all_experiments.py --out outputs/experiments/full_run.md
```

External baseline checks use the same held-out split:

```bash
python tools/eval_baselines.py --model lightgcn --ens-seeds 0 1 2 --dump lgcn_baseline
python tools/eval_baselines.py --model hgnn --ens-seeds 0 1 2 --dump hgnn_baseline
python tools/eval_baselines.py --model magnn --ens-seeds 0 1 2 --dump magnn_baseline
python tools/eval_ta_baseline.py --ens-seeds 0 1 2 --dump ta_baseline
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

## AI-Generated Content Notice

AI assistance was used for parts of the report writing, repository
documentation, and architecture figure drafting. All such content has been
manually reviewed by the project authors. See `AI_GENERATED_CONTENT.md` and
`paper_report/figures/README.md` for the explicit annotation of AI-assisted and
programmatically generated artifacts.
