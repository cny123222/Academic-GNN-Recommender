"""GNN-CENTRIC residual fusion (assignment requires a GNN).

Uses HeteroRecommender in feat_residual mode:
    logit = feat_head(struct_feats)        # starts at a heuristic blend
            + gnn_gate * decoder(GNN embeddings)   # gnn_gate init 0 -> learned correction

So the GNN begins at the structural ceiling (no dilution) and learns an ADDITIVE
correction from message-passing embeddings. Engineered per-pair features
(1-hop CN/AA, 2-hop, content cosine, degrees) feed the structural head; the GNN
encoder feeds the correction. Evaluated on the faithful ruler vs CNS (disc 0.963).
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw, build_hetero_data       # noqa: E402
from src.models.hgnn import HeteroRecommender           # noqa: E402
from src.splits import NegativeSampler                  # noqa: E402
from src.metrics import ranking_metrics                 # noqa: E402
from tools.eval_fusion_holdout import three_way_split   # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)
raw = load_raw()
P = raw.num_papers; nA = raw.num_authors
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
tst_pairs = np.concatenate([tst_pos, tst_neg])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

# ---- engineered structural features (train-graph only) ----
cit = np.asarray(raw.citation).astype(np.int64)
rows = np.r_[cit[:, 0], cit[:, 1]]; cols = np.r_[cit[:, 1], cit[:, 0]]
A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(P, P)); A.sum_duplicates(); A.data[:] = 1.0
pdeg = np.asarray(A.sum(1)).ravel()
w = np.zeros(P); m = pdeg > 1; w[m] = 1.0 / np.log(pdeg[m]); W = sp.diags(w)
a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
arow, acol = [], []
for a, ps in a2p.items():
    arow.extend([a] * len(ps)); acol.extend(ps)
Pr = sp.csr_matrix((np.ones(len(arow)), (arow, acol)), shape=(nA, P)); Pr.data[:] = 1.0
adeg = np.asarray(Pr.sum(1)).ravel()
R1 = Pr.dot(A); R1aa = (Pr.dot(W)).dot(A); R2 = R1.dot(A); R2w = (R1.dot(W)).dot(A)
Xf = raw.paper_feature
profn = torch.zeros(nA, Xf.size(1))
for a, ps in a2p.items():
    profn[a] = Xf[torch.tensor(ps)].mean(0)
profn = F.normalize(profn, dim=1); Xn = F.normalize(Xf, dim=1)
Xn_dev = Xn.to(dev)
a2p_t = {a: torch.tensor(ps, device=dev) for a, ps in a2p.items()}


def maxcos(pairs):
    """max cosine between target paper and author's referenced papers (feat_sim_max)."""
    out = np.zeros(len(pairs), dtype=np.float32)
    byauth = defaultdict(list)
    for i, (a, p) in enumerate(pairs):
        byauth[int(a)].append((int(p), i))
    for a, items in byauth.items():
        prof_idx = a2p_t.get(a)
        if prof_idx is None:
            continue
        ps = torch.tensor([p for p, _ in items], device=dev)
        idx = [i for _, i in items]
        sim = Xn_dev[ps] @ Xn_dev[prof_idx].T   # (n_p, |Pa|)
        out[idx] = sim.max(1).values.cpu().numpy()
    return out


def feats(pairs):
    a = pairs[:, 0]; p = pairs[:, 1]
    cn = np.asarray(R1[a, p]).ravel(); aa = np.asarray(R1aa[a, p]).ravel()
    h2 = np.asarray(R2[a, p]).ravel(); h2w = np.asarray(R2w[a, p]).ravel()
    ad = adeg[a]; pd = pdeg[p]; jac = cn / np.maximum(ad + pd - cn, 1.0)
    cos = (profn[torch.tensor(a)] * Xn[torch.tensor(p)]).sum(1).numpy()
    mc = maxcos(pairs)
    return np.column_stack([np.log1p(cn), np.log1p(aa), np.log1p(h2), np.log1p(h2w),
                            np.log1p(ad), np.log1p(pd), jac, cos, mc, (cn == 0).astype(float)])


neg_a = train_pos[:, 0].copy()
neg_p = np.random.randint(0, P, size=len(neg_a))
tr_pairs = np.concatenate([train_pos, np.column_stack([neg_a, neg_p])])
tr_y = np.r_[np.ones(len(train_pos)), np.zeros(len(neg_a))].astype(np.float32)
Ftr = feats(tr_pairs); Fte = feats(tst_pairs)
mu = Ftr.mean(0); sd = Ftr.std(0) + 1e-6
Ftr = (Ftr - mu) / sd; Fte = (Fte - mu) / sd
FD = Ftr.shape[1]
Ftr_t = torch.tensor(Ftr, dtype=torch.float, device=dev)
Fte_t = torch.tensor(Fte, dtype=torch.float, device=dev)
print(f"features dim={FD}, train={len(tr_pairs)}", flush=True)

data = build_hetero_data(raw, ref_edges=train_pos, device=dev)
afeat = torch.zeros(nA, Xf.size(1))
for a, ps in a2p.items():
    afeat[a] = Xf[torch.tensor(ps)].mean(0)
afeat = afeat.to(dev)

init_w = [0.4, 0.4, 0.1, 0.1, 0.0, 0.0, 0.2, 0.3, 0.4, 0.0]  # emphasise cn/aa/cos/maxcos
model = HeteroRecommender(
    data.metadata(), num_authors=nA, num_papers=P, paper_in_dim=Xf.size(1),
    hidden_dim=256, out_dim=128, author_in_dim=256, num_layers=3, dropout=0.2,
    use_attention=True, author_feat_init=afeat,
    extra_feat_dim=FD, feat_residual=True, feat_init_weights=init_w,
).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
bce = nn.BCEWithLogitsLoss()
tr_pt = torch.tensor(tr_pairs.T, device=dev, dtype=torch.long)
yt = torch.tensor(tr_y, device=dev)
t0 = time.time()
for ep in range(600):
    model.train()
    z = model.encode(data)
    logit = model.score(z, tr_pt, extra_feat=Ftr_t)
    loss = bce(logit, yt)
    opt.zero_grad(); loss.backward(); opt.step()
    if ep % 100 == 0 or ep == 599:
        print(f"ep{ep} loss={loss.item():.4f} gate={model.gnn_gate.item():.3f} ({time.time()-t0:.0f}s)", flush=True)

model.eval()
with torch.no_grad():
    z = model.encode(data)
    te_pt = torch.tensor(tst_pairs.T, device=dev, dtype=torch.long)
    gnn = model.score(z, te_pt, extra_feat=Fte_t).cpu().numpy()

pnb = defaultdict(set)
for x, y in cit:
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
cns = np.load("logs/cns_warm.npz")["tst"].mean(0).astype(np.float64)
print("\n=== AUC: fusion-GNN vs CNS ===", flush=True)
for nm, s in [("fusGNN", gnn), ("CNS", cns)]:
    fa = ranking_metrics(tst_y, s)["roc_auc"]
    da = ranking_metrics(tst_y[disc], s[disc])["roc_auc"]
    ca = ranking_metrics(tst_y[~disc], s[~disc])["roc_auc"]
    print(f"  {nm}: full={fa:.4f} conn={ca:.4f} disc={da:.4f}", flush=True)
print(f"\ngate={model.gnn_gate.item():.4f}  Spearman(fusGNN,CNS)={np.corrcoef(rankdata(gnn),rankdata(cns))[0,1]:.4f}", flush=True)
np.save("outputs/scores/gnn_fusion_hold.npy", gnn)
