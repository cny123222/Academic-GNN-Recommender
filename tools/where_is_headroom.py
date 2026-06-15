"""Answer: is CNS really bad on the disconnected region, and is that where the
macro-F1 headroom is? Two setups side by side on the SAME pairs:

  (A) MASKED setup  -> the old claim "CNS disc_auc ~0.80" came from here
  (B) FAITHFUL setup (board-like, no masking) -> CNS disc_auc, per-region errors

Per-region error breakdown at the global board threshold tells us WHERE the
macro-F1 is actually lost, so we know if "improve disconnected" is even the lever.
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import threshold_for_pos_rate, ranking_metrics, thresholded_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

BFRAC = 0.4952
raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

# faithful CNS scores (full-graph trained v28 pool)
V28 = ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"]
cns = np.mean([(lambda z: z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"])(np.load(f"logs/{n}.npz")) for n in V28], 0).astype(np.float64)

a2p = defaultdict(set)
for a, p in train_pos:
    a2p[int(a)].add(int(p))
pnb = defaultdict(set)
for x, y in np.asarray(raw.citation).astype(np.int64):
    pnb[int(x)].add(int(y)); pnb[int(y)].add(int(x))


def connected(a, p):
    r = a2p.get(a)
    if not r:
        return False
    if p in r:
        return True
    nb = pnb.get(p)
    return bool(nb) and len(r & nb) > 0


disc = np.fromiter((not connected(int(a), int(p)) for a, p in tst_pairs), dtype=bool, count=len(tst_y))

thr = threshold_for_pos_rate(cns, BFRAC)
pred = (cns >= thr).astype(int)

print("=" * 70)
print(f"global threshold thr={thr:.4f}  global macro-F1={thresholded_metrics(tst_y, cns, threshold=thr)['macro_f1']:.4f}")
print("=" * 70)
for nm, m in [("CONNECTED", ~disc), ("DISCONNECTED", disc)]:
    yy = tst_y[m]; pp = pred[m]; ss = cns[m]
    n = int(m.sum()); pos = int(yy.sum())
    auc = ranking_metrics(yy, ss)["roc_auc"]
    fp = int(((pp == 1) & (yy == 0)).sum()); fn = int(((pp == 0) & (yy == 1)).sum())
    err = fp + fn
    print(f"{nm:13s} n={n:6d} ({m.mean()*100:4.1f}%)  pos_rate={yy.mean():.3f}  "
          f"CNS_auc={auc:.4f}  errors={err} (FP={fp} FN={fn})  err_rate={err/n:.3f}")
print("=" * 70)
print("reading: where are errors concentrated, and is CNS_auc on disc actually low?")
