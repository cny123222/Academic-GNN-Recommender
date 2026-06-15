"""Logit-blend two cached test score arrays and write a submission CSV."""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import load_scores, make_submission  # noqa: E402


def _looks_like_logits(arr: np.ndarray) -> bool:
    """predict_cnsgnn --ens-agg logit caches mean logits, not probabilities."""
    return float(arr.min()) < -0.01 or float(arr.max()) > 1.01


def logit_blend(arrays):
    if all(_looks_like_logits(a) for a in arrays):
        return np.mean(arrays, axis=0)
    z = [np.log(np.clip(a, 1e-6, 1 - 1e-6) / (1 - np.clip(a, 1e-6, 1 - 1e-6))) for a in arrays]
    return np.mean(z, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True, help="score cache names under outputs/scores/")
    ap.add_argument("--out", required=True, help="submission basename (no .csv)")
    ap.add_argument("--frac-pos", type=float, default=0.49,
                    help="target positive rate for threshold (Phase-A style)")
    args = ap.parse_args()
    scores = [load_scores(n) for n in args.names]
    if len(set(len(s) for s in scores)) != 1:
        raise ValueError("score lengths differ")
    blended = logit_blend(scores)
    thr = threshold_for_pos_rate(blended, args.frac_pos)
    path, stats = make_submission(blended, thr, name=args.out)
    print(f"blend {args.names} -> {path}", flush=True)
    print(f"frac_pred_pos={stats['frac_pred_pos']:.4f} thr={stats['threshold']:.4f}", flush=True)


if __name__ == "__main__":
    main()
