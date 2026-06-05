"""Build a calibrated normalized-blend submission CSV from cached TEST scores.

This is the val_random-chosen counterpart to src/ensemble.py: it does NOT tune
anything on hard-val. You pass the model names + convex weights (chosen on the
test-matched val_random) and a target positive rate; it min-max normalizes each
model's test scores to [0,1], blends, thresholds at the requested frac, and
writes the CSV. It only writes a local file -- it does NOT upload to Kaggle.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import load_scores, save_scores, write_submission  # noqa: E402


def _norm(x):
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi == lo else (x - lo) / (hi - lo)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--weights", nargs="+", type=float, required=True)
    p.add_argument("--frac", type=float, default=0.48, help="target positive rate")
    p.add_argument("--name", type=str, default="blend_valrand")
    args = p.parse_args()

    assert len(args.models) == len(args.weights), "models/weights length mismatch"
    w = np.asarray(args.weights, dtype=np.float64)
    w = w / w.sum()

    blend = np.zeros(0)
    for name, wi in zip(args.models, w):
        s = _norm(np.asarray(load_scores(name), dtype=np.float64))
        blend = s * wi if blend.size == 0 else blend + s * wi

    thr = threshold_for_pos_rate(blend, args.frac)
    pred = (blend >= thr).astype(np.int64)
    save_scores(args.name, blend)
    path = write_submission(pred, name=args.name)
    print(f"models={list(zip(args.models, [round(float(x),3) for x in w]))}")
    print(f"frac_target={args.frac} thr={thr:.5f} frac_pred_pos={pred.mean():.4f}")
    print(f"submission -> {path}")


if __name__ == "__main__":
    main()
