"""Train the meta-path-instance CNS-GNN and write a test submission.

Thin wrapper around ``src.cnsgnn_pipeline.train_cnsgnn``. See ``HANDOFF.md`` for the
champion recipe (v14: ``--coauthor --ens-seeds 0 1 2``).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cnsgnn_pipeline import train_cnsgnn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--coauthor", action="store_true",
                    help="add the A-coauthor-A-cite-P instance channel (v14)")
    ap.add_argument("--select-splits", type=int, default=1,
                    help="number of per-author Phase-A splits; epoch/pos-rate are the medians")
    ap.add_argument("--ens-agg", choices=["mean", "rank", "logit"], default="mean",
                    help="how to aggregate the seed ensemble before thresholding")
    ap.add_argument("--heads", type=int, default=1, help="attention heads over connectors (v15)")
    ap.add_argument("--learn-temp", action="store_true", help="learned attention temperature (v15)")
    ap.add_argument("--id-emb", type=int, default=0,
                    help="collaborative-filtering author ID embedding dim (0=off) (v16)")
    ap.add_argument("--paper-id", action="store_true", help="also embed papers (rejected; cold-start)")
    ap.add_argument("--id-wd", type=float, default=None, help="weight decay for ID embeddings")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--name", type=str, default="v13_cnsgnn")
    args = ap.parse_args()
    train_cnsgnn(args)


if __name__ == "__main__":
    main()
