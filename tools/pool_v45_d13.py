"""Analyze v45 (n2v-feature-fused crossview pool) vs d13 champion, and build pooled
board candidates. Feature-level fusion should be MORE decorrelated from d13 than the
output-blend axis was -> pooling should add genuine board gain.
"""
from __future__ import annotations
import sys
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.metrics import threshold_for_pos_rate            # noqa: E402

d13 = np.load("outputs/scores/auto_d13_aggressive_pool.npy").astype(np.float64)
v45 = np.load("outputs/scores/v45_n2vfeat_crossview.npy").astype(np.float64)
v42 = np.load("outputs/scores/v42_d13_n2v_w012.npy").astype(np.float64) if False else None
assert len(d13) == len(v45)


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


print(f"corr(d13, v45) spearman = {np.corrcoef(rankdata(d13), rankdata(v45))[0,1]:.4f}")

rd, rv = rk(d13), rk(v45)
g_d13 = (d13 >= threshold_for_pos_rate(d13, 0.4952)).astype(int)
for w in (0.30, 0.40, 0.50):
    pool = (1 - w) * rd + w * rv
    g = (pool >= threshold_for_pos_rate(pool, 0.4952)).astype(int)
    flips = int((g != g_d13).sum())
    print(f"pool d13*(1-{w}) + v45*{w}: flips vs d13 = {flips} ({flips/len(g)*100:.2f}%) pos={g.mean():.4f}")
    np.save(f"outputs/scores/v46_pool_w{int(w*100):02d}.npy", pool)
