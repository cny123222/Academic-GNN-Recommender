"""Clean region-wise AUC: CNS vs content vs structural, on faithful held-out.

Decides whether region-ROUTING (use content/structural on disconnected pairs,
CNS on connected) is a live lever. Fast (no training).
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, ".")
from src.data import load_raw                                # noqa: E402
from src.splits import NegativeSampler                       # noqa: E402
from src.metrics import ranking_metrics                      # noqa: E402
from tools.eval_fusion_holdout import three_way_split        # noqa: E402

raw = load_raw()
A, P = raw.num_authors, raw.num_papers
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)

sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

# connectivity partition (same as gnn_disc_probe)
a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
a2pset = {a: set(ps) for a, ps in a2p.items()}
pnb = defaultdict(set)
for x, yy in np.asarray(raw.citation).astype(np.int64):
    pnb[int(x)].add(int(yy)); pnb[int(yy)].add(int(x))


def conn(a, p):
    r = a2pset.get(a)
    if not r:
        return False
    if p in r:
        return True
    nb = pnb.get(p)
    return bool(nb) and len(r & nb) > 0


disc = np.fromiter((not conn(int(a), int(p)) for a, p in tst_pairs), dtype=bool, count=len(tst_pairs))
print(f"held-out pairs={len(tst_pairs)} disc_share={disc.mean():.3f} "
      f"pos_in_disc={y[disc].mean():.3f} pos_in_conn={y[~disc].mean():.3f}", flush=True)

# --- candidate scorers ---
cns = np.load("logs/cns_warm.npz")["tst"].mean(0).astype(np.float64)

# content: mean & max cosine of paper p to author's referenced papers
X = raw.paper_feature
Xn = torch.nn.functional.normalize(X, dim=1)
afeat = torch.zeros(A, X.size(1))
for a, ps in a2p.items():
    afeat[a] = Xn[torch.tensor(ps)].mean(0)
afeat_n = torch.nn.functional.normalize(afeat, dim=1)


def content_mean(pairs):
    a = torch.tensor(pairs[:, 0], dtype=torch.long)
    p = torch.tensor(pairs[:, 1], dtype=torch.long)
    return (afeat_n[a] * Xn[p]).sum(1).numpy()


def content_max(pairs, bs=200000):
    out = np.zeros(len(pairs))
    for i in range(0, len(pairs), bs):
        sl = slice(i, i + bs)
        a = pairs[sl, 0]; p = pairs[sl, 1]
        vals = np.zeros(len(a))
        for j, (aa, pp) in enumerate(zip(a, p)):
            ps = a2p.get(int(aa))
            if ps:
                vals[j] = float((Xn[torch.tensor(ps)] @ Xn[int(pp)]).max())
        out[sl] = vals
    return out


cmean = content_mean(tst_pairs)
cmax = content_max(tst_pairs)

print("\n=== region AUC ===", flush=True)
for nm, sc in [("CNS", cns), ("content_mean", cmean), ("content_max", cmax)]:
    fa = ranking_metrics(y, sc)["roc_auc"]
    da = ranking_metrics(y[disc], sc[disc])["roc_auc"] if disc.sum() > 0 and 0 < y[disc].mean() < 1 else float("nan")
    ca = ranking_metrics(y[~disc], sc[~disc])["roc_auc"] if (~disc).sum() > 0 and 0 < y[~disc].mean() < 1 else float("nan")
    print(f"  {nm:14s}: full={fa:.4f} conn={ca:.4f} disc={da:.4f}", flush=True)
