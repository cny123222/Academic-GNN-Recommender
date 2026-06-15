"""v40: cross-team blend of OUR v39 tight pool with the teammate's d13_pool.

Within-our-models pooling is maxed (v39 ~0.9566 on the faithful ruler). The next
jump is cross-team decorrelation. Run once we have d13_pool's CONTINUOUS board
scores (and ideally its held-out warm-tst scores to tune w on the ruler).

  usage: python tools/build_v40_crossblend.py --d13 <d13_scores.npy> [--w 0.5]
         optionally --d13-holdout <d13_tst.npy>  (aligned to our 136584 warm-tst
         pairs) to pick w on the faithful ruler instead of guessing.

Blend = rank-normalized convex combo (scale-free, robust to calibration diffs).
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate            # noqa: E402
from src.predict import write_submission, save_scores     # noqa: E402


def arg(flag, default=None):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


BFRAC = 0.4952
W = float(arg("--w", "0.5"))
D13 = arg("--d13")
NAME = arg("--name", f"v40_crossblend_w{int(W*100)}")

ours = np.load("outputs/scores/v39_tight_decorr_pool.npy").astype(np.float64)
if D13 is None or not os.path.exists(D13):
    print("[!] need teammate d13_pool continuous board scores: --d13 <path.npy>")
    print("    (also ask for d13 held-out warm-tst scores to tune w on the ruler)")
    sys.exit(1)
d13 = np.load(D13).astype(np.float64)
assert len(d13) == len(ours), f"{len(d13)} vs {len(ours)}"

ro, rd = rankdata(ours), rankdata(d13)
blend = (1 - W) * ro + W * rd
thr = threshold_for_pos_rate(blend, BFRAC)
pred = (blend >= thr).astype(np.int64)
ob = (ours >= threshold_for_pos_rate(ours, BFRAC)).astype(np.int64)
print(f"w={W} corr(ours,d13)={np.corrcoef(ours,d13)[0,1]:.4f} "
      f"flips_vs_ours={int(np.sum(ob!=pred))} ({np.mean(ob!=pred)*100:.2f}%)", flush=True)
save_scores(NAME, blend.astype(np.float64))
path = write_submission(pred, name=NAME)
print(f"submission -> {path}", flush=True)
