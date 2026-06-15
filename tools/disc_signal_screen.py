"""Decisive screen: can ANY heuristic RESCUE the disconnected region?

A rescue signal must either beat CNS's disc AUC (0.967) standalone, or RAISE it
when rank-blended with CNS. We test board-deployable, GNN-aligned heuristics on
the FAITHFUL ruler's disconnected subgroup (full graph, no masking):
  - content  feat_sim_max (author profile <-> paper)
  - coauthor-cited count   |coauthors(a) ∩ citers(p)|     (social bridge)
  - CF        co-citing-author profile similarity          (collaborative filtering)
  - 2-hop author bridge    a -> q(cited by a) -> author who also cites p ... via CF
Any blend that pushes disc AUC > 0.967 is a real lever; otherwise disconnected is
already near CNS ceiling and the lever is a stronger CNS pool, not a heuristic.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.baselines import BASELINES                 # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import ranking_metrics             # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

device = "cuda" if torch.cuda.is_available() else "cpu"
raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

V28 = ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"]
cns = np.mean([(lambda z: z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"])(np.load(f"logs/{n}.npz")) for n in V28], 0).astype(np.float64)

# structures (full train graph)
a2p = defaultdict(set)
for a, p in train_pos:
    a2p[int(a)].add(int(p))
citers = defaultdict(set)
for a, ps in a2p.items():
    for p in ps:
        citers[p].add(a)
pnb = defaultdict(set)
for x, y in np.asarray(raw.citation).astype(np.int64):
    pnb[int(x)].add(int(y)); pnb[int(y)].add(int(x))
coauth = defaultdict(set)
for u, v in np.asarray(raw.coauthor).astype(np.int64):
    coauth[int(u)].add(int(v)); coauth[int(v)].add(int(u))


def connected(a, p):
    r = a2p.get(a)
    if not r:
        return False
    if p in r:
        return True
    nb = pnb.get(p)
    return bool(nb) and len(r & nb) > 0


disc = np.fromiter((not connected(int(a), int(p)) for a, p in tst_pairs), dtype=bool, count=len(tst_y))
print(f"disc: n={int(disc.sum())} pos_rate={tst_y[disc].mean():.3f}  CNS disc_auc={ranking_metrics(tst_y[disc], cns[disc])['roc_auc']:.4f}", flush=True)

# ---- signals ----
t0 = time.time()
content = np.asarray(BASELINES["feat_sim_max"]().fit(raw, train_pos).score(tst_pairs), dtype=np.float64)

# author profiles for CF
pf = raw.paper_feature.to(device)
pf_n = torch.nn.functional.normalize(pf, dim=1)
prof = torch.zeros(raw.num_authors, pf.shape[1], device=device)
cnt = torch.zeros(raw.num_authors, 1, device=device)
ta = torch.tensor(train_pos[:, 0], device=device); tp = torch.tensor(train_pos[:, 1], device=device)
prof.index_add_(0, ta, pf[tp]); cnt.index_add_(0, ta, torch.ones(len(ta), 1, device=device))
prof_n = torch.nn.functional.normalize(prof / cnt.clamp(min=1.0), dim=1)
citer_sum = torch.zeros(raw.num_papers, pf.shape[1], device=device)
citer_sum.index_add_(0, tp, prof_n[ta])
ncite = np.bincount(train_pos[:, 1], minlength=raw.num_papers).astype(np.float64)

a_arr = tst_pairs[:, 0]; p_arr = tst_pairs[:, 1]
at = torch.tensor(a_arr, device=device); pt = torch.tensor(p_arr, device=device)
cf_sum = (prof_n[at] * citer_sum[pt]).sum(1).cpu().numpy()
cf_mean = cf_sum / np.maximum(ncite[p_arr], 1)

co_cnt = np.zeros(len(tst_pairs))
for i in range(len(tst_pairs)):
    cs = coauth.get(int(a_arr[i])); ci = citers.get(int(p_arr[i]))
    if cs and ci:
        co_cnt[i] = len(cs & ci) if len(cs) < len(ci) else len(ci & cs)
print(f"signals built {time.time()-t0:.1f}s", flush=True)

signals = {"content": content, "cf_sum": cf_sum, "cf_mean": cf_mean, "coauth_cited": co_cnt}

cns_auc = ranking_metrics(tst_y[disc], cns[disc])["roc_auc"]
print(f"\n{'signal':14s} {'standalone':>10s}  best-blend-with-CNS (w: auc)", flush=True)
for nm, s in signals.items():
    sa = ranking_metrics(tst_y[disc], s[disc])["roc_auc"]
    rc = rankdata(cns[disc]); rs = rankdata(s[disc])
    blends = []
    for w in (0.05, 0.1, 0.2, 0.3):
        b = (1 - w) * rc + w * rs
        blends.append((w, ranking_metrics(tst_y[disc], b)["roc_auc"]))
    best = max(blends, key=lambda x: x[1])
    flag = "  <-- BEATS CNS" if best[1] > cns_auc + 1e-4 else ""
    print(f"{nm:14s} {sa:10.4f}  best w={best[0]} auc={best[1]:.4f} (CNS={cns_auc:.4f}){flag}", flush=True)
