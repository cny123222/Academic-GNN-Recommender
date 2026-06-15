"""Content-based transductive pseudo-labeling for the DISCONNECTED region.

Root cause: 0% of training positives are disconnected, so a supervised model
never learns to rank disconnected positives. The only source of disconnected
positive signal is the unlabeled test set (raw.test_refs). We select the
highest content-similarity DISCONNECTED test pairs as pseudo-positives, inject
them into the content tower's TRAINING LOSS, and check whether disc-AUC rises
toward CNS's 0.963.

Leakage guards:
  * pseudo-positives drawn from raw.test_refs (deploy set), never from the
    held-out faithful-ruler pairs.
  * any pseudo pair that coincides with a held-out pair is dropped.
  * selection signal = raw mean-profile cosine (independent of the learned tower).
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import ranking_metrics             # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)
raw = load_raw()
X = raw.paper_feature.to(dev)
P, D = X.shape
Xn = F.normalize(X, dim=1)

train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
n_auth = int(max(a2p) + 1)
prof = torch.zeros(n_auth, D, device=dev)
for a, ps in a2p.items():
    prof[a] = X[torch.tensor(ps, device=dev)].mean(0)
profn = F.normalize(prof, dim=1)

pnb = defaultdict(set)
for x, y in np.asarray(raw.citation).astype(np.int64):
    pnb[int(x)].add(int(y)); pnb[int(y)].add(int(x))
a2pset = {a: set(ps) for a, ps in a2p.items()}


def conn(a, p):
    r = a2pset.get(a)
    if not r:
        return False
    if p in r:
        return True
    nb = pnb.get(p)
    return bool(nb) and len(r & nb) > 0


disc = np.fromiter((not conn(int(a), int(p)) for a, p in tst_pairs), dtype=bool, count=len(tst_pairs))

# ---- select disconnected pseudo-positives from deploy test_refs ----
tref = np.asarray(raw.test_refs).astype(np.int64)
heldout = set(map(tuple, tst_pairs.tolist()))
# raw mean-profile cosine for each test_ref (independent selection signal)
ta = torch.tensor(tref[:, 0], device=dev, dtype=torch.long)
tp_ = torch.tensor(tref[:, 1], device=dev, dtype=torch.long)
cos = (profn[ta] * Xn[tp_]).sum(1).cpu().numpy()
# disconnected test_refs only, drop held-out overlaps
print("scanning test_refs connectivity...", flush=True)
t0 = time.time()
tref_disc = np.fromiter((not conn(int(a), int(p)) for a, p in tref), dtype=bool, count=len(tref))
print(f"  test_refs disc_share={tref_disc.mean():.3f} ({time.time()-t0:.0f}s)", flush=True)
cand = np.flatnonzero(tref_disc)
cand = cand[np.argsort(-cos[cand])]  # highest content-sim disc test pairs first


def run(n_pseudo):
    torch.manual_seed(0)
    pseudo = []
    for i in cand:
        a, p = int(tref[i, 0]), int(tref[i, 1])
        if (a, p) in heldout:
            continue
        pseudo.append((a, p))
        if len(pseudo) >= n_pseudo:
            break
    pseudo = np.array(pseudo, dtype=np.int64) if pseudo else np.zeros((0, 2), np.int64)
    aug = np.concatenate([train_pos, pseudo]) if len(pseudo) else train_pos

    class TT(nn.Module):
        def __init__(self, d, h=256, o=128):
            super().__init__()
            self.fa = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, o))
            self.fp = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, o))

        def forward(self, ae, pe):
            return (self.fa(ae) * self.fp(pe)).sum(-1)

    m = TT(D).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
    bce = nn.BCEWithLogitsLoss()
    tp = torch.tensor(aug, device=dev, dtype=torch.long)
    pa, pp = tp[:, 0], tp[:, 1]
    Nn = len(tp); BS = 8192
    for ep in range(15):
        perm = torch.randperm(Nn, device=dev)
        for i in range(0, Nn, BS):
            idx = perm[i:i + BS]
            a = pa[idx]; pp2 = pp[idx]
            neg = torch.randint(0, P, (len(idx),), device=dev)
            ae = prof[a]
            sp = m(ae, X[pp2]); sn = m(ae, X[neg])
            logits = torch.cat([sp, sn]); lab = torch.cat([torch.ones_like(sp), torch.zeros_like(sn)])
            loss = bce(logits, lab); opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        a = torch.tensor(tst_pairs[:, 0], device=dev, dtype=torch.long)
        p = torch.tensor(tst_pairs[:, 1], device=dev, dtype=torch.long)
        sc = m(prof[a], X[p]).cpu().numpy()
    da = ranking_metrics(tst_y[disc], sc[disc])["roc_auc"]
    fa = ranking_metrics(tst_y, sc)["roc_auc"]
    return da, fa, len(pseudo)


cns = np.load("logs/cns_warm.npz")["tst"].mean(0).astype(np.float64)
cns_disc = ranking_metrics(tst_y[disc], cns[disc])["roc_auc"]
print(f"\nCNS disc-AUC = {cns_disc:.4f}  (target to beat)\n", flush=True)
print(f"{'n_pseudo':>9s} {'disc_AUC':>9s} {'full_AUC':>9s}", flush=True)
for npc in [0, 5000, 20000, 50000, 100000, 200000]:
    da, fa, n = run(npc)
    flag = "  *** BEATS CNS ***" if da > cns_disc else ""
    print(f"{n:>9d} {da:>9.4f} {fa:>9.4f}{flag}", flush=True)
