"""Can a feature-GNN beat CNS (disc-AUC 0.963) on the DISCONNECTED region?

Decisive go/no-go for the GNN bet. Trains the hetero recommender on the SAME
faithful split used by the ruler, with a content author prior (mean USE emb of
referenced papers -> inductive signal for disc pairs), then measures disc/conn/
full AUC vs CNS. If disc-AUC > 0.963, the architecture can attack our error and
the bet is alive; otherwise we need a different design.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw, build_hetero_data       # noqa: E402
from src.models.hgnn import HeteroRecommender           # noqa: E402
from src.splits import NegativeSampler                  # noqa: E402
from src.metrics import ranking_metrics                 # noqa: E402
from tools.eval_fusion_holdout import three_way_split   # noqa: E402
from collections import defaultdict                      # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)
raw = load_raw()
P = raw.num_papers; A = raw.num_authors
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)

# faithful held-out pairs (same construction as ruler_faithful)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

# build graph from TRAIN positives only (board-faithful: model never sees held-out)
data = build_hetero_data(raw, ref_edges=train_pos, device=dev)

# content author prior: mean USE emb of referenced papers
X = raw.paper_feature
a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
afeat = torch.zeros(A, X.size(1))
for a, ps in a2p.items():
    afeat[a] = X[torch.tensor(ps)].mean(0)
afeat = afeat.to(dev)

# connectivity partition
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
print(f"A={A} P={P} disc_share={disc.mean():.3f} dev={dev}", flush=True)

model = HeteroRecommender(
    data.metadata(), num_authors=A, num_papers=P, paper_in_dim=X.size(1),
    hidden_dim=256, out_dim=128, author_in_dim=256, num_layers=3, dropout=0.2,
    use_attention=True, author_feat_init=afeat,
).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
bce = nn.BCEWithLogitsLoss()

tp = torch.tensor(train_pos, device=dev, dtype=torch.long)
pa, pp = tp[:, 0], tp[:, 1]
N = len(tp)
t0 = time.time()
NEG = 2
EPOCHS = 800
for ep in range(EPOCHS):
    model.train()
    z = model.encode(data)
    neg_p = torch.randint(0, P, (N * NEG,), device=dev)
    neg_a = pa.repeat(NEG)
    pos_pairs = torch.stack([pa, pp])
    neg_pairs = torch.stack([neg_a, neg_p])
    sp = model.score(z, pos_pairs)
    sn = model.score(z, neg_pairs)
    logits = torch.cat([sp, sn])
    labels = torch.cat([torch.ones_like(sp), torch.zeros_like(sn)])
    loss = bce(logits, labels)
    opt.zero_grad(); loss.backward(); opt.step()
    if ep % 50 == 0 or ep == EPOCHS - 1:
        print(f"ep{ep} loss={loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)

model.eval()
with torch.no_grad():
    z = model.encode(data)
    tpt = torch.tensor(tst_pairs.T, device=dev, dtype=torch.long)
    scores = []
    for i in range(0, tpt.size(1), 200000):
        scores.append(model.score(z, tpt[:, i:i + 200000]).cpu().numpy())
    gnn = np.concatenate(scores)

cns = np.load("logs/cns_warm.npz")["tst"].mean(0).astype(np.float64)
print("\n=== AUC comparison ===", flush=True)
for nm, sc in [("GNN", gnn), ("CNS", cns)]:
    fa = ranking_metrics(tst_y, sc)["roc_auc"]
    da = ranking_metrics(tst_y[disc], sc[disc])["roc_auc"]
    ca = ranking_metrics(tst_y[~disc], sc[~disc])["roc_auc"]
    print(f"  {nm}: full={fa:.4f} conn={ca:.4f} disc={da:.4f}", flush=True)
sp = np.corrcoef(rankdata(gnn), rankdata(cns))[0, 1]
print(f"\nSpearman(GNN,CNS)={sp:.4f}", flush=True)
da_g = ranking_metrics(tst_y[disc], gnn[disc])["roc_auc"]
print(f"VERDICT: GNN disc-AUC {da_g:.4f} {'BEATS' if da_g>0.963 else 'BELOW'} CNS 0.963", flush=True)
np.save("outputs/scores/gnn_probe_hold.npy", gnn)
