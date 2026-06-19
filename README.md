# Academic-GNN-Recommender

Final Project for SJTU-CS3319. Academic paper recommendation as author–paper
link prediction over a heterogeneous graph (authors, papers, coauthor & citation
edges), submitted to Kaggle.

## Quickstart

```bash
# training env (auto-uses GPU if available)
conda create -n ds-gnn python=3.10 -y && conda activate ds-gnn
pip install torch --index-url https://download.pytorch.org/whl/cu121  # CUDA-matched
pip install -r requirements.txt

python -m src.data                 # sanity-check data loading
python run.py hgnn --epochs 200    # train the HGNN
python run.py ensemble --models hgnn graph_heuristic feature_sim popularity lightgcn
```

## Slides

Course presentation (Slidev, v51 narrative) lives in [`slides/`](slides/). See [`slides/README.md`](slides/README.md) for `npm run dev`, export, and Netlify deploy.

## 📄 Start here: [`HANDOFF.md`](HANDOFF.md)

Full context lives in [`HANDOFF.md`](HANDOFF.md): current status, repo layout,
environment setup, how to run, design decisions, operational guardrails, and the
active CNS/ruler/pool-search workflow. Per-run results are logged in
[`experiments.md`](experiments.md); the longer daily campaign ledger is in
[`PLAN_NEXT.md`](PLAN_NEXT.md).

### Current engineering focus

Recent work is concentrated on the CNS-GNN submission pipeline and the
board-faithful validation tools:

- `tools/ruler_faithful.py` reconstructs the aligned held-out ruler without
  masking paper edges, then evaluates disconnected-vs-connected behavior under
  the board-like positive rate.
- `tools/pool_search.py --deployable` searches aligned `logs/*.npz` CNS dumps for
  deployable pool compositions at the fixed board positive rate (`0.4952`).
- `tools/build_v39_tightpool.py` materializes the current self-contained tight
  CNS pool when its member board dumps are present.
- `tools/build_v40_crossblend.py` blends that pool with teammate `d13_pool`
  continuous board scores; it should be used only with comparable score dumps,
  and ideally with aligned held-out scores for weight selection.

See the "Current status update" section at the top of `HANDOFF.md` before
running new experiments or preparing a submission.
