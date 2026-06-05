"""Build the v7 candidate: per-author min-max blend of structural features.

Fits the chosen features on the FULL train graph (no held-out -- test pairs are
disjoint from train, so there is no leakage), scores the test pairs, applies
per-author min-max to each feature (the test set is dense, ~268 pairs/author, so
this is where the normalization helps most), blends with the val_random-chosen
weights, calibrates to the target positive rate, and writes the CSV.

Writes a local file only; it does NOT upload to Kaggle.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import save_scores, write_submission  # noqa: E402

# val_random-chosen blend (honest held-out 0.9413): metapath_aa 0.5 + jaccard 0.25 + RA 0.25
DEFAULT_WEIGHTS = {"metapath_aa": 0.5, "jaccard": 0.25, "resource_allocation": 0.25}


def _pa_minmax(scores, authors):
    out = np.array(scores, dtype=np.float64)
    order = np.argsort(authors, kind="stable")
    for g in np.split(order, np.where(np.diff(authors[order]) != 0)[0] + 1):
        s = scores[g]
        lo, hi = s.min(), s.max()
        out[g] = (s - lo) / (hi - lo) if hi > lo else 0.5
    return out


def _global_minmax(x):
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frac", type=float, default=0.49)
    p.add_argument("--name", type=str, default="v7_pa_metaaa_blend")
    p.add_argument("--norm", choices=["per_author", "global"], default="per_author")
    p.add_argument("--weights", nargs="+", default=None,
                   help="name:weight pairs, e.g. metapath_aa:0.5 jaccard:0.5")
    args = p.parse_args()

    raw = load_raw()
    test_pairs = raw.test_refs
    test_authors = test_pairs[:, 0].astype(np.int64)
    if args.weights:
        w = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in args.weights}
    else:
        w = DEFAULT_WEIGHTS
    wsum = sum(w.values())

    blend = np.zeros(len(test_pairs), dtype=np.float64)
    for name, wi in w.items():
        b = BASELINES[name]()
        b.fit(raw, raw.train_refs)            # fit on the FULL train graph
        s = np.asarray(b.score(test_pairs), dtype=np.float64)
        norm = _pa_minmax(s, test_authors) if args.norm == "per_author" else _global_minmax(s)
        blend += (wi / wsum) * norm
        print(f"  scored {name:18s} w={wi/wsum:.3f} norm={args.norm}")

    thr = threshold_for_pos_rate(blend, args.frac)
    pred = (blend >= thr).astype(np.int64)
    save_scores(args.name, blend)
    path = write_submission(pred, name=args.name)
    print(f"\nweights={ {k: round(v/wsum,3) for k,v in w.items()} }")
    print(f"frac_target={args.frac} thr={thr:.6f} frac_pred_pos={pred.mean():.4f}")
    print(f"submission -> {path}")


if __name__ == "__main__":
    main()
