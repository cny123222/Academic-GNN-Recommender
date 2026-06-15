"""Learned two-tower CONTENT model on USE embeddings — does it beat CNS on the
DISCONNECTED region (where 80% of our errors live and CNS scores ~0)?

CNS is structural: no graph path -> no signal -> disc positives & negatives both
score ~0 (unrankable). Our content baseline feat_sim_max is UNLEARNED max-cosine
and underperforms CNS. This trains a small two-tower MLP on the 512-d USE
embeddings (author profile = mean of cited papers' embeddings) to learn a content
ranker, then measures disc-region AUC vs CNS on the faithful ruler.

If content disc-AUC > CNS disc-AUC -> regime-split (content for disc, CNS for
conn) finally has a winning ingredient -> real path past 0.962.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                       # noqa: E402
from src.splits import NegativeSampler              # noqa: E402
from src.metrics import ranking_metrics             # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)
raw = load_raw()
X = raw.paper_feature.to(dev)                        # (P, 512) L2-ish USE emb
P, D = X.shape
print(f"P={P} D={D} device={dev}", flush=True)

train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

# author profile = mean USE embedding of cited papers (train_pos only)
a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
n_auth = int(max(a2p) + 1) if a2p else 1
prof = torch.zeros(n_auth, D, device=dev)
for a, ps in a2p.items():
    prof[a] = X[torch.tensor(ps, device=dev)].mean(0)
print(f"built {len(a2p)} author profiles", flush=True)

# connectivity partition for the held-out test pairs
pnb = defaultdict(set)
for x, y in np.asarray(raw.citation).astype(np.int64):
    pnb[int(x)].add(int(y)); pnb[int(y)].add(int(x))
a2pset = {a: set(ps) for a, ps in a2p.items()}


def connected(a, p):
    r = a2pset.get(a)
    if not r:
        return False
    if p in r:
        return True
    nb = pnb.get(p)
    return bool(nb) and len(r & nb) > 0


disc = np.fromiter((not connected(int(a), int(p)) for a, p in tst_pairs),
                   dtype=bool, count=len(tst_pairs))
print(f"disc_share={disc.mean():.3f} disc_pos={tst_y[disc].mean():.3f}", flush=True)


class TwoTower(nn.Module):
    def __init__(self, d, h=256, out=128):
        super().__init__()
        self.fa = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, out))
        self.fp = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, out))

    def emb(self, ae, pe):
        return self.fa(ae), self.fp(pe)

    def forward(self, ae, pe):
        za, zp = self.emb(ae, pe)
        return (za * zp).sum(-1)


model = TwoTower(D).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
bce = nn.BCEWithLogitsLoss()

tp = torch.tensor(train_pos, device=dev, dtype=torch.long)
pos_a, pos_p = tp[:, 0], tp[:, 1]
N = len(tp); BS = 8192
auth_ids = pos_a  # for profiles index
t0 = time.time()
for ep in range(15):
    perm = torch.randperm(N, device=dev)
    tot = 0.0
    for i in range(0, N, BS):
        idx = perm[i:i + BS]
        a = pos_a[idx]; pp = pos_p[idx]
        neg_p = torch.randint(0, P, (len(idx),), device=dev)  # random neg papers
        ae = prof[a]
        pos_pe = X[pp]; neg_pe = X[neg_p]
        sp = model(ae, pos_pe); sn = model(ae, neg_pe)
        logits = torch.cat([sp, sn]); labels = torch.cat([torch.ones_like(sp), torch.zeros_like(sn)])
        loss = bce(logits, labels)
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item() * len(idx)
    if ep % 3 == 0 or ep == 14:
        print(f"ep{ep} loss={tot/N:.4f} ({time.time()-t0:.0f}s)", flush=True)

# score held-out test pairs
model.eval()
with torch.no_grad():
    tpa = torch.tensor(tst_pairs[:, 0], device=dev, dtype=torch.long)
    tpp = torch.tensor(tst_pairs[:, 1], device=dev, dtype=torch.long)
    cs = []
    for i in range(0, len(tpa), 65536):
        ae = prof[tpa[i:i + 65536]]; pe = X[tpp[i:i + 65536]]
        cs.append(model(ae, pe).cpu().numpy())
    content_score = np.concatenate(cs)

# CNS held-out (board-faithful dump)
cns = np.load("logs/cns_warm.npz")["tst"].mean(0).astype(np.float64)

print("\n=== DISC region AUC (the battleground) ===", flush=True)
c_auc = ranking_metrics(tst_y[disc], content_score[disc])["roc_auc"]
n_auc = ranking_metrics(tst_y[disc], cns[disc])["roc_auc"]
print(f"  learned-content disc AUC = {c_auc:.4f}", flush=True)
print(f"  CNS             disc AUC = {n_auc:.4f}", flush=True)
print(f"  --> content {'BEATS' if c_auc > n_auc else 'loses to'} CNS on disc by {c_auc-n_auc:+.4f}", flush=True)

print("\n=== full-region AUC ===", flush=True)
print(f"  content full AUC = {ranking_metrics(tst_y, content_score)['roc_auc']:.4f}", flush=True)
print(f"  CNS     full AUC = {ranking_metrics(tst_y, cns)['roc_auc']:.4f}", flush=True)

# correlation with CNS (decorrelation check)
sp = np.corrcoef(rankdata(content_score), rankdata(cns))[0, 1]
print(f"\nSpearman(content, CNS) = {sp:.4f}", flush=True)
np.save("outputs/scores/content_tower_hold.npy", content_score)
print("saved outputs/scores/content_tower_hold.npy", flush=True)
