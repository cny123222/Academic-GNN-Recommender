"""Build a cold-start-up-weighted CNS pool (v26 family).

v25 (board 0.96216, new best) confirmed that the semantic-kNN cold-start axis transfers net-positive
to the board even at 1/7 weight, with zero negative transfer. This builder amplifies that confirmed
axis: it keeps the 6 v23 CNS members (each weight 1.0) and adds the semantic-kNN member(s) at a
configurable weight W (>1 up-weights the cold-start axis).

Usage:
    # single-member up-weight (no K=10 deploy needed):
    python tools/build_v26_pool.py --sem-weight 2.0 --members semknn20
    # dual decorrelated cold-start members (after K=10 deploy):
    python tools/build_v26_pool.py --sem-weight 1.5 --members semknn10 semknn20
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

V23_MEMBERS = (("base", "logs/pool_base.npz"), ("cv", "logs/pool_cv.npz"),
               ("meta", "logs/pool_meta.npz"), ("cvbag", "logs/pool_cvbag.npz"),
               ("dropbag", "logs/pool_dropbag.npz"))
SEM_PATHS = {"semknn10": "logs/pool_semknn10.npz", "semknn20": "logs/pool_semknn20.npz"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem-weight", type=float, default=2.0,
                    help="weight assigned to EACH cold-start (semknn) member")
    ap.add_argument("--members", nargs="+", default=["semknn20"],
                    help="which semknn members to include")
    ap.add_argument("--name", default=None)
    ap.add_argument("--write", action="store_true",
                    help="actually write the submission csv (default: dry-run probe)")
    args = ap.parse_args()

    name = args.name or f"v26_sem_{'_'.join(args.members)}_w{args.sem_weight:g}"

    parts, weights, fracs = [], [], []
    for tag, path in V23_MEMBERS:
        d = np.load(path)
        parts.append(d["seed_scores"].mean(0)); weights.append(1.0)
        fracs.append(float(d["bfrac"]))
        print(f"{tag}: w=1.0 bfrac={float(d['bfrac']):.4f}", flush=True)

    v20 = np.load("outputs/scores/v20_cnsgnn.npy")
    parts.append(1.0 / (1.0 + np.exp(-v20))); weights.append(1.0); fracs.append(0.4971)
    print("v20drop: w=1.0 bfrac=0.4971", flush=True)

    for tag in args.members:
        d = np.load(SEM_PATHS[tag])
        parts.append(d["seed_scores"].mean(0)); weights.append(args.sem_weight)
        fracs.append(float(d["bfrac"]))
        print(f"{tag}: w={args.sem_weight:g} bfrac={float(d['bfrac']):.4f}", flush=True)

    lens = {i: len(p) for i, p in enumerate(parts)}
    assert len(set(lens.values())) == 1, f"length mismatch: {lens}"

    w = np.array(weights)[:, None]
    pool = (np.stack(parts) * w).sum(0) / w.sum()
    bfrac = float(np.median(fracs))
    thr = threshold_for_pos_rate(pool, bfrac)
    pred_bin = (pool >= thr).astype(np.int64)
    sharp = float(np.mean((pool > 0.4) & (pool < 0.6)))

    cold_w = args.sem_weight * len(args.members) / (w.sum())
    print(f"\nname={name}  members={[t for t, _ in V23_MEMBERS] + ['v20drop'] + args.members}",
          flush=True)
    print(f"cold-start axis weight share={cold_w:.3f}  n_test={len(pool)}", flush=True)
    print(f"frac_pred_pos={pred_bin.mean():.4f}  thr={thr:.4f}  sharp(0.4-0.6)={sharp:.3f}",
          flush=True)

    r = np.load("outputs/scores/v23_cnsgnn_bag_pool.npy")
    rbin = (r >= threshold_for_pos_rate(r, 0.4950)).astype(np.int64)
    corr = float(np.corrcoef(pool, r)[0, 1])
    agree = float(np.mean(rbin == pred_bin))
    n_flip = int(np.sum(rbin != pred_bin))
    print(f"vs v23: score corr={corr:.4f}  label agreement={agree:.4f}  flips={n_flip}", flush=True)

    if args.write:
        save_scores(name, pool)
        path = write_submission(pred_bin, name=name)
        print(f"submission -> {path}", flush=True)
    else:
        print("(dry-run; pass --write to emit csv)", flush=True)


if __name__ == "__main__":
    main()
