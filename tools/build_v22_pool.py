"""Build the v22 diverse-pool submission.

Mirrors the honest held-out greedy winner (logs/pool_v3_ws.log):
    {crossview7 + drop_bag3 + fusion5 + meta3 + fusion5b}
    config-level prob mean  ->  SELECT 0.9556 / TEST 0.9561 (sharp 0.028)
vs the shipped v21 pool 0.9527 -- a +0.0034 honest held-out lift, the largest
of the project, driven by two NEW decorrelation axes:
  * concat-fusion MAGNN (full-graph message passing, 10 seeds split into two
    5-seed members exactly like fusion5/fusion5b in the held-out greedy);
  * negative-sample bagging (drop_bag = dropout-SSL config retrained with a
    different TRAINING-negative stream, --neg-seed 200).

Members (full-data builds):
  pool_cv.npz       crossview CNS-GNN, 3 seeds   (v21 member, reused)
  pool_meta.npz     meta CNS-GNN, 3 seeds        (v21 member, reused)
  pool_dropbag.npz  dropout CNS-GNN neg-seed 200, 3 seeds   (logs/v22_build.sh)
  pool_magnn.npz    concat-fusion MAGNN, 10 seeds -> two 5-seed members
Threshold to the median Phase-A pos-rate of the CNS members (v21 protocol).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

NAME = "v22_cnsgnn_magnn_pool"


def main():
    members = {}
    fracs = []
    for tag, path in (("cv", "logs/pool_cv.npz"), ("meta", "logs/pool_meta.npz"),
                      ("dropbag", "logs/pool_dropbag.npz")):
        d = np.load(path)
        seeds = d["seed_scores"]                      # (n_seeds, n_test) probabilities
        members[tag] = seeds.mean(0)
        fracs.append(float(d["bfrac"]))
        print(f"{tag}: {seeds.shape[0]} seeds, bfrac={float(d['bfrac']):.4f}", flush=True)

    d = np.load("logs/pool_magnn.npz")
    ms = d["seed_scores"]
    assert ms.shape[0] == 10, f"expected 10 MAGNN seeds, got {ms.shape[0]}"
    members["magnn_a"] = ms[:5].mean(0)               # mirrors fusion5 / fusion5b
    members["magnn_b"] = ms[5:].mean(0)
    print(f"magnn: {ms.shape[0]} seeds -> two 5-seed members", flush=True)

    lens = {k: len(v) for k, v in members.items()}
    assert len(set(lens.values())) == 1, f"length mismatch: {lens}"

    pool = np.mean(np.stack(list(members.values())), axis=0)   # equal-weight config-level mean
    bfrac = float(np.median(fracs))
    thr = threshold_for_pos_rate(pool, bfrac)
    pred_bin = (pool >= thr).astype(np.int64)
    sharp = float(np.mean((pool > 0.4) & (pool < 0.6)))

    print(f"\npool members={list(members.keys())}  n_test={len(pool)}", flush=True)
    print(f"pos_rates={[round(f, 4) for f in fracs]}  -> median bfrac={bfrac:.4f}", flush=True)
    print(f"frac_pred_pos={pred_bin.mean():.4f}  thr={thr:.4f}  sharp(0.4-0.6)={sharp:.3f}", flush=True)

    v21_path = "outputs/scores/v21_cnsgnn_pool.npy"
    if os.path.exists(v21_path):
        v21 = np.load(v21_path)
        corr = float(np.corrcoef(pool, v21)[0, 1])
        v21_thr = threshold_for_pos_rate(v21, 0.4950)
        agree = float(np.mean((v21 >= v21_thr) == pred_bin))
        print(f"vs v21: score corr={corr:.4f}  label agreement={agree:.4f}", flush=True)

    save_scores(NAME, pool)
    path = write_submission(pred_bin, name=NAME)
    print(f"submission -> {path}", flush=True)


if __name__ == "__main__":
    main()
