"""P1+P2: offline CNS-pool search on the FAITHFUL ruler.

All cv_*.npz dumps share the same 136584 warm-tst pairs (random negs ~98.6% disc,
~25% of positives disc) -> natural distribution is already board-like (pos~0.50,
disc~0.59). We score any pool = mean of member tst probabilities, threshold at the
board pos-rate 0.4952, and report global macro-F1 (+ disconnected-subgroup mF1).
This lets us A/B pool COMPOSITIONS offline (the proven pooling lever).
"""
from __future__ import annotations

import glob
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import thresholded_metrics, threshold_for_pos_rate  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

BFRAC = 0.4952
raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
N = len(tst_y)

# connectivity (full train graph)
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


disc = np.fromiter((not connected(int(a), int(p)) for a, p in tst_pairs), dtype=bool, count=N)

# load all aligned dumps
scores = {}
for f in sorted(glob.glob("logs/*.npz")):
    nm = os.path.splitext(os.path.basename(f))[0]
    try:
        z = np.load(f)
        if "tst" not in z.files or "tst_y" not in z.files:
            continue
        if z["tst_y"].shape[0] != N or not np.array_equal(z["tst_y"].astype(int), tst_y):
            continue
        s = z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"]
        scores[nm] = s.astype(np.float64)
    except Exception:
        continue
print(f"aligned dumps: {len(scores)}  (pos={tst_y.mean():.3f} disc={disc.mean():.3f})", flush=True)


def gmf1(s):
    thr = threshold_for_pos_rate(s, BFRAC)
    full = thresholded_metrics(tst_y, s, threshold=thr)["macro_f1"]
    dmf1 = thresholded_metrics(tst_y[disc], s[disc], threshold=thr)["macro_f1"]
    return full, dmf1


def pool(names):
    return np.mean([scores[n] for n in names], axis=0)


# held-out dump -> board pool dump (members we can actually deploy on the board)
DEPLOYABLE = {
    "ab_base": "pool_base", "cv_ref": "pool_cv", "meta3": "pool_meta",
    "cv_bag3": "pool_cvbag", "drop_bag3": "pool_dropbag", "cv_sem20_3": "pool_semknn20",
    "cv_ep": "pool_cvep", "cv_big": "pool_cvbig", "fusion5_repro": "pool_fusion",
    "cv_sem10_3": "pool_semknn10", "meta_bag3": "pool_metabag",
}
if "--deployable" in sys.argv:
    keep = {k: v for k, v in scores.items() if k in DEPLOYABLE}
    scores = keep
    print(f"\n[deployable mode] restricted to {len(scores)} members with board scores: {sorted(scores)}", flush=True)


V28 = [n for n in ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"] if n in scores]
print("\n--- single members (top 15 by full mF1) ---", flush=True)
singles = sorted(((gmf1(s)[0], nm) for nm, s in scores.items()), reverse=True)
for m, nm in singles[:15]:
    print(f"  {nm:20s} full={m:.4f} disc={gmf1(scores[nm])[1]:.4f}", flush=True)

if V28:
    f28, d28 = gmf1(pool(V28))
    print(f"\nv28 pool ({len(V28)} members): full={f28:.4f} disc={d28:.4f}", flush=True)

# greedy forward selection maximizing full mF1
print("\n--- greedy forward selection (max full mF1) ---", flush=True)
cand = list(scores.keys())
chosen = []
best_full = -1
while True:
    best = None
    for c in cand:
        if c in chosen:
            continue
        f, _ = gmf1(pool(chosen + [c]))
        if best is None or f > best[0]:
            best = (f, c)
    if best is None or best[0] <= best_full + 1e-5:
        break
    best_full = best[0]; chosen.append(best[1])
    f, d = gmf1(pool(chosen))
    print(f"  +{best[1]:20s} -> full={f:.4f} disc={d:.4f}  ({len(chosen)} members)", flush=True)
    if len(chosen) >= 12:
        break
print(f"\nbest greedy pool ({len(chosen)}): {chosen}", flush=True)
print(f"final: full={gmf1(pool(chosen))[0]:.4f} disc={gmf1(pool(chosen))[1]:.4f}", flush=True)
