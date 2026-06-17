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

Full context — current status, results (first Kaggle submission **public 0.896**),
repo layout, environment setup, how to run, design decisions, and the prioritized
**next steps** — lives in [`HANDOFF.md`](HANDOFF.md). Per-run results are logged in
[`experiments.md`](experiments.md).
