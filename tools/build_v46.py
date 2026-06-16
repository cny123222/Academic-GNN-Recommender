"""v46 board candidate: pool d13 champion with the n2v-FEATURE-FUSED crossview member
(v45). Held-out (same split, random negs): d13 + 0.4*v45 = +0.0025 vs d13, and +0.0030
vs adding the identical baseline member -> gain causally attributed to n2v fusion, not
member-count dilution (the control v44 lacked).

usage: python tools/build_v46.py [--w 0.40] [--name v46_d13_n2vfeat]
"""
from __future__ import annotations
import sys
import numpy as np

sys.path.insert(0, ".")
from src.metrics import threshold_for_pos_rate          # noqa: E402
from src.predict import write_submission, save_scores    # noqa: E402


def arg(flag, d):
    return type(d)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else d


W = arg("--w", 0.40)
NAME = arg("--name", "v46_d13_n2vfeat")
d13 = np.load("outputs/scores/auto_d13_aggressive_pool.npy").astype(np.float64)
v45 = np.load("outputs/scores/v45_n2vfeat_crossview.npy").astype(np.float64)


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


pool = (1 - W) * rk(d13) + W * rk(v45)
g_d13 = (d13 >= threshold_for_pos_rate(d13, 0.4952)).astype(int)
g = (pool >= threshold_for_pos_rate(pool, 0.4952)).astype(int)
print(f"v46 = d13 + {W}*v45  flips vs d13 = {int((g!=g_d13).sum())} ({(g!=g_d13).mean()*100:.2f}%) pos={g.mean():.4f}")
save_scores(NAME, pool)
print("submission ->", write_submission(g, name=NAME))
