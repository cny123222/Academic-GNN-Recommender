"""P1 viability scan: for every aligned held-out dump, report single-model
faithful-ruler strength (full / disc macro-F1, disc AUC) and Spearman rank
correlation vs the v39 pool. Goal: decide whether ANY non-CNS family is both
strong (full mF1 high) AND decorrelated (low Spearman) enough to break 0.9566.
"""
from __future__ import annotations

import glob
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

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


def auc(y, s):
    o = np.argsort(s)
    r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    npos = y.sum(); nneg = len(y) - npos
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def gmf1(s):
    thr = threshold_for_pos_rate(s, BFRAC)
    full = thresholded_metrics(tst_y, s, threshold=thr)["macro_f1"]
    dmf1 = thresholded_metrics(tst_y[disc], s[disc], threshold=thr)["macro_f1"]
    return full, dmf1


# v39 pool (greedy tight pool members on held-out)
V39 = ["cv_sem20_3", "cv_ep", "drop_bag3", "fusion5_repro", "meta3", "cv_sem10_3"]
V39 = [n for n in V39 if n in scores]
v39 = np.mean([scores[n] for n in V39], axis=0)
v39r = rankdata(v39)
v39_full, v39_disc = gmf1(v39)
print(f"aligned dumps: {len(scores)}  pos={tst_y.mean():.3f} disc={disc.mean():.3f}", flush=True)
print(f"v39 pool: full={v39_full:.4f} disc={v39_disc:.4f} discAUC={auc(tst_y[disc], v39[disc]):.4f}\n", flush=True)

rows = []
for nm, s in scores.items():
    full, dmf1 = gmf1(s)
    da = auc(tst_y[disc], s[disc])
    sp = np.corrcoef(rankdata(s), v39r)[0, 1]
    rows.append((full, dmf1, da, sp, nm))

# sort by full mF1
rows.sort(reverse=True)
print(f"{'member':24s} {'full':>7s} {'disc':>7s} {'discAUC':>8s} {'sp_v39':>7s}", flush=True)
for full, dmf1, da, sp, nm in rows:
    flag = ""
    if full >= 0.94 and sp <= 0.96:
        flag = "  <-- STRONG+DECORR"
    print(f"{nm:24s} {full:7.4f} {dmf1:7.4f} {da:8.4f} {sp:7.4f}{flag}", flush=True)

# highlight: best decorrelated (sp<=0.95) member's pool gain when added to v39
print("\n--- adding each decorrelated member (sp<=0.96) to v39 (equal-weight) ---", flush=True)
cand = [(full, sp, nm) for full, dmf1, da, sp, nm in rows if sp <= 0.96 and nm not in V39]
cand.sort(reverse=True)
for full, sp, nm in cand[:15]:
    newpool = np.mean([scores[n] for n in V39] + [scores[nm]], axis=0)
    nf, nd = gmf1(newpool)
    print(f"  +{nm:22s} single_full={full:.4f} sp={sp:.3f} -> v39+it full={nf:.4f} ({nf-v39_full:+.4f})", flush=True)
