"""v39: tight decorrelated CNS pool found by the FAITHFUL ruler (pool_search --deployable).

Faithful ruler: this 6-member pool = full mF1 0.9561 / disc 0.8922, vs v28 pool
0.9538 / 0.8859 (+0.0023 global, +0.0063 disc). It drops v28's weak members
(ab_base/cv_bag3/meta_bag3) and up-weights the decorrelated fusion/meta/semknn
axes. All members have board inference (logs/pool_*.npz), so it is directly
deployable. Threshold fixed at the board-validated pos-rate 0.4952 so this tests
the COMPOSITION change, not a calibration shift.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate            # noqa: E402
from src.predict import write_submission, save_scores     # noqa: E402

NAME = "v39_tight_decorr_pool"
BFRAC = 0.4952
# held-out members (faithful-ruler greedy) -> board dumps
MEMBERS = [
    ("cv_sem20_3", "logs/pool_semknn20.npz"),
    ("cv_ep", "logs/pool_cvep.npz"),
    ("drop_bag3", "logs/pool_dropbag.npz"),
    ("fusion5_repro", "logs/pool_fusion.npz"),
    ("meta3", "logs/pool_meta.npz"),
    ("cv_sem10_3", "logs/pool_semknn10.npz"),
]

parts = []
for tag, path in MEMBERS:
    d = np.load(path)
    s = d["seed_scores"]
    parts.append(s.mean(0))
    print(f"{tag:14s} <- {path}  {s.shape[0]} seeds  bfrac={float(d['bfrac']):.4f}", flush=True)

lens = {len(p) for p in parts}
assert len(lens) == 1, f"length mismatch: {lens}"
pool = np.mean(np.stack(parts), axis=0)
thr = threshold_for_pos_rate(pool, BFRAC)
pred = (pool >= thr).astype(np.int64)

v28 = np.load("outputs/scores/v28_cnsgnn_tuned_pool.npy")
v28b = (v28 >= threshold_for_pos_rate(v28, BFRAC)).astype(np.int64)
print(f"\nn_members={len(parts)} n_test={len(pool)} thr={thr:.4f} frac_pred_pos={pred.mean():.4f}", flush=True)
print(f"vs v28: corr={np.corrcoef(pool, v28)[0,1]:.4f} agree={np.mean(v28b==pred):.4f} flips={int(np.sum(v28b!=pred))}", flush=True)

save_scores(NAME, pool)
path = write_submission(pred, name=NAME)
print(f"submission -> {path}", flush=True)
