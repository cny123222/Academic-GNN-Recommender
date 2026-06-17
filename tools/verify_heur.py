"""VERIFY the suspicious +0.017 from graph heuristics. Check (a) standalone AUC of the
heuristic features, (b) clean train-sel -> eval-tst gain (no CV), (c) whether the heuristic
leaks the held-out positive. If CN separates pos/random-neg legitimately it should ALSO be
near-zero correlation with the existing 'overlap' connector if it's new info -- or redundant.
"""
from __future__ import annotations
import sys
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, ".")
from src.data import load_raw                                       # noqa: E402
from src.splits import NegativeSampler                             # noqa: E402
from src.metrics import _best_macro_f1_threshold, thresholded_metrics, ranking_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split              # noqa: E402
from tools.eval_cnsgnn import build_overlap                        # noqa: E402

raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))].astype(int)
tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

a2p_set = defaultdict(set)
for a, p in train_pos:
    a2p_set[int(a)].add(int(p))
a2p_set = dict(a2p_set)
p2p = defaultdict(list)
for u, v in raw.citation:
    p2p[int(u)].append(int(v)); p2p[int(v)].append(int(u))
p2p = {k: np.array(sorted(set(v))) for k, v in p2p.items()}
cite_deg = np.ones(raw.num_papers)
for k, v in p2p.items():
    cite_deg[k] = len(v)


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return (r / (len(x) - 1)).astype(np.float32)


def heur_on(pairs):
    cn = np.zeros(len(pairs), dtype=np.float32); aa = np.zeros(len(pairs), dtype=np.float32)
    ra = np.zeros(len(pairs), dtype=np.float32)
    for i, (a, p) in enumerate(pairs):
        ps = a2p_set.get(int(a))
        if not ps:
            continue
        nb = p2p.get(int(p))
        if nb is None:
            continue
        inter = ps.intersection(nb.tolist())
        if inter:
            cn[i] = len(inter)
            aa[i] = sum(1.0 / np.log(cite_deg[q] + 1.0) for q in inter)
            ra[i] = sum(1.0 / cite_deg[q] for q in inter)
    return cn, aa, ra


cn_t, aa_t, ra_t = heur_on(tst_pairs)
_, ov_t = build_overlap(tst_pairs, a2p_set, p2p, cite_deg)
ov_t = ov_t.astype(np.float32)

print("standalone test AUC (random-neg held-out):")
for nm, f in (("common_neighbors", cn_t), ("adamic_adar", aa_t), ("resource_alloc", ra_t), ("build_overlap ov", ov_t)):
    auc = ranking_metrics(tst_y, f)["roc_auc"]
    thr = _best_macro_f1_threshold(tst_y, f).threshold
    m = thresholded_metrics(tst_y, f, thr)["macro_f1"]
    print(f"  {nm:18s} AUC={auc:.4f}  best-mF1(self-thr)={m:.4f}  nonzero_frac={ (f>0).mean():.3f}")
print(f"\ncorr(CN, ov) = {np.corrcoef(cn_t, ov_t)[0,1]:.4f}   (if ~1.0 -> redundant with existing connector)")
print(f"pos nonzero CN = {(cn_t[tst_y==1]>0).mean():.3f}   neg nonzero CN = {(cn_t[tst_y==0]>0).mean():.3f}")
# is CN just = ov? check exact equality fraction
print(f"frac CN==ov exactly = {np.mean(np.isclose(cn_t, ov_t)):.3f}")
