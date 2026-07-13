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
  built by `tools/build_gbdt_board.py`; see `tools/README.md` for the stable
  entry-point map.
- `run.py`: early-course baseline CLI for starter-style baselines, HGNN,
  LightGCN, and simple ensembles. The final CAPER workflow uses `tools/`.
- `data/`: course-provided input files. `feature.pkl` is tracked with Git LFS.
- `docs/`: focused engineering notes, including generated artifact contracts in
  `docs/ARTIFACTS.md`.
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

# Pull large versioned artifacts such as data/feature.pkl and the final CSV.
git lfs pull

# If you do not use the conda file, install a CUDA-matched torch first:
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Sanity check:

```bash
python -m src.data
```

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
files. See `docs/ARTIFACTS.md` for the difference between held-out `.npz` dumps
and board `.npy` score vectors, their expected shapes, and common split-seed
pitfalls.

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

To submit a regenerated CSV, use the repository wrapper instead of the raw
Kaggle CLI when the CLI upload hangs at 0%:

```bash
python tools/kaggle_submit.py \
  -c cs-3319-02-project-2-recommendation-systems-2026-spring \
  -f outputs/submissions/v51_bw60_pr4970.csv \
  -m "v51_bw60_pr4970"
```

## Reproduce Report Experiments

Held-out experiments use a per-author train/select/test split and reuse cached
held-out model dumps for expensive GNN paths.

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

The figure script writes to `paper_report/figures/` and expects the curated
experiment logs under `outputs/experiments/`.

The paper can be rebuilt with:

```bash
cd paper_report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The Slidev deck can be rebuilt from `slides/`:

```bash
./compile_slides.sh
```

## AI-Generated Content Notice

AI assistance was used for parts of the report writing, repository
documentation, and architecture figure drafting. All such content has been
manually reviewed by the project authors. See `AI_GENERATED_CONTENT.md` and
`paper_report/figures/README.md` for the explicit annotation of AI-assisted and
programmatically generated artifacts.
