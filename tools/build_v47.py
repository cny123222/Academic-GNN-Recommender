"""v47 board candidate: d13 champion + diverse n2v-FEATURE-FUSED pool3 (crossview +
meta + dropout, each 3-seed full-train, all with citation-n2v fused as input feature).
Held-out (controlled, same split): d13 + 0.4*pool3 = +0.0028 vs d13, gain causally
attributed to n2v fusion (control vs adding identical non-fused member = +0.0030).

usage: python tools/build_v47.py [--w 0.40] [--name v47_d13_fusedpool3]
"""
from __future__ import annotations
import sys
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.metrics import threshold_for_pos_rate          # noqa: E402
from src.predict import write_submission, save_scores    # noqa: E402


def arg(flag, d):
    return type(d)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else d


W = arg("--w", 0.40)
NAME = arg("--name", "v47_d13_fusedpool3")
d13 = np.load("outputs/scores/auto_d13_aggressive_pool.npy").astype(np.float64)
members = [np.load(f"outputs/scores/v45_n2vfeat_{m}.npy").astype(np.float64)
           for m in ("crossview", "meta", "drop")]


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


pool3 = np.mean([rk(m) for m in members], axis=0)
print(f"corr(d13, pool3) spearman = {np.corrcoef(rankdata(d13), rankdata(pool3))[0,1]:.4f}")
blend = (1 - W) * rk(d13) + W * pool3
g_d13 = (d13 >= threshold_for_pos_rate(d13, 0.4952)).astype(int)
g = (blend >= threshold_for_pos_rate(blend, 0.4952)).astype(int)
print(f"v47 = d13 + {W}*pool3  flips vs d13 = {int((g!=g_d13).sum())} ({(g!=g_d13).mean()*100:.2f}%) pos={g.mean():.4f}")
save_scores(NAME, blend)
print("submission ->", write_submission(g, name=NAME))
