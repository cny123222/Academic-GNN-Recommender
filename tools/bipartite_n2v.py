"""Bipartite-CF axis: node2vec on the AUTHOR-PAPER citation bipartite graph.

Learns author AND paper embeddings in one space via random walks
(author->paper->author->...). Score(a,p)=cos(emb[author], emb[paper]) -- a direct
collaborative-filtering signal, distinct from d13 (metapath attention) and the
paper-paper citation node2vec. Validated on d13's own held-out.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

import numpy as np
import scipy.sparse as ssp
import torch
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                                # noqa: E402
from src.splits import NegativeSampler                       # noqa: E402
from src.metrics import thresholded_metrics, threshold_for_pos_rate, ranking_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split        # noqa: E402


def arg(flag, d):
    return type(d)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else d


DIM = arg("--dim", 192); EPOCHS = arg("--epochs", 10); WL = arg("--walk-length", 20)
WPN = arg("--walks-per-node", 8); WIN = 5; NEG = 5
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
raw = load_raw()
A, P = raw.num_authors, raw.num_papers
N = P + A                       # papers [0,P), authors [P, P+A)
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)

# bipartite edges (leak-safe: train_pos only): paper <-> author(offset P)
pa = train_pos[:, 1].astype(np.int64)
au = train_pos[:, 0].astype(np.int64) + P
G = ssp.csr_matrix((np.ones(len(pa) * 2, np.int8),
                    (np.concatenate([pa, au]), np.concatenate([au, pa]))), shape=(N, N))
G.data[:] = 1
indptr = torch.tensor(G.indptr, dtype=torch.long, device=dev)
indices = torch.tensor(G.indices, dtype=torch.long, device=dev)
deg = (indptr[1:] - indptr[:-1]).clamp(min=0)
print(f"bipartite: N={N} edges={len(G.indices)} isolated={int((deg==0).sum())} ({time.time()-t0:.0f}s)", flush=True)


@torch.no_grad()
def gen(starts):
    n = starts.numel(); walk = torch.empty(n, WL, dtype=torch.long, device=dev); cur = starts.clone()
    walk[:, 0] = cur
    for t in range(1, WL):
        d = deg[cur]; off = (torch.rand(n, device=dev) * d.clamp(min=1)).long()
        nxt = indices[indptr[cur] + off]; cur = torch.where(d > 0, nxt, cur); walk[:, t] = cur
    return walk


emb = torch.nn.Embedding(N, DIM).to(dev); ctx = torch.nn.Embedding(N, DIM).to(dev)
torch.nn.init.normal_(emb.weight, std=0.1); torch.nn.init.zeros_(ctx.weight)
opt = torch.optim.Adam(list(emb.parameters()) + list(ctx.parameters()), lr=0.01)
alln = torch.arange(N, device=dev)
for ep in range(EPOCHS):
    perm = alln.repeat(WPN); perm = perm[torch.randperm(perm.numel(), device=dev)]; tot = 0.0; nb = 0
    for s in range(0, perm.numel(), 4096):
        w = gen(perm[s:s + 4096]); ce, co = [], []
        for j in range(WL):
            for k in range(max(0, j - WIN), min(WL, j + WIN + 1)):
                if k != j:
                    ce.append(w[:, j]); co.append(w[:, k])
        ci = torch.cat(ce); cc = torch.cat(co); ec = emb(ci); pc = ctx(cc)
        pos = torch.nn.functional.logsigmoid((ec * pc).sum(1))
        ng = ctx(torch.randint(0, N, (ci.numel(), NEG), device=dev))
        neg = torch.nn.functional.logsigmoid(-(ec.unsqueeze(1) * ng).sum(2)).sum(1)
        loss = -(pos + neg).mean(); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
    print(f"  epoch {ep}: loss={tot/max(nb,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

U = emb.weight.detach().cpu()
np.save("outputs/scores/n2v_bipartite_emb.npy", U.numpy().astype(np.float32))
Un = torch.nn.functional.normalize(U, dim=1)

sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
pairs = np.concatenate([tst_pos, tst_neg]); y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
d = np.load("logs/d13_pure_hold.npz"); assert np.array_equal(d["tst_y"].astype(int), y)
d13 = d["tst"].mean(0).astype(np.float64)

# direct CF score: cos(author_emb, paper_emb)
aemb = Un[torch.tensor(pairs[:, 0] + P, dtype=torch.long)]
pemb = Un[torch.tensor(pairs[:, 1], dtype=torch.long)]
cf = (aemb * pemb).sum(1).numpy()


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


axBP = rk(cf)
axA = None
try:
    UA = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1)
    a2p = defaultdict(list)
    for a, p in train_pos:
        a2p[int(a)].append(int(p))
    apr = torch.zeros(A, UA.size(1))
    for a, ps in a2p.items():
        apr[a] = UA[torch.tensor(ps)].mean(0)
    apr = torch.nn.functional.normalize(apr, dim=1)
    mean = (apr[torch.tensor(pairs[:, 0])] * UA[torch.tensor(pairs[:, 1])]).sum(1).numpy()
    mx = np.zeros(len(pairs))
    for j, (a, p) in enumerate(zip(pairs[:, 0], pairs[:, 1])):
        ps = a2p.get(int(a))
        if ps:
            mx[j] = float((UA[torch.tensor(ps)] @ UA[int(p)]).max())
    axA = 0.5 * (rk(mean) + rk(mx))
except Exception as e:
    print("axisA load failed:", e)

rd13 = rk(d13)
base = thresholded_metrics(y, d13, threshold_for_pos_rate(d13, 0.4952))["macro_f1"]
print(f"\nd13 base={base:.4f}  axisBP AUC={ranking_metrics(y,cf)['roc_auc']:.4f}  "
      f"corr(d13,BP)={np.corrcoef(rankdata(d13),rankdata(cf))[0,1]:.3f}", flush=True)
if axA is not None:
    print(f"corr(A,BP)={np.corrcoef(rankdata(axA),rankdata(axBP))[0,1]:.3f}", flush=True)
for w in (0.04, 0.08, 0.12, 0.16):
    bl = (1 - w) * rd13 + w * axBP
    mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
    print(f"  d13 + {w:.2f}*BP: mF1={mf:.4f} ({mf-base:+.4f})", flush=True)
if axA is not None:
    for wa, wb in [(0.12, 0.04), (0.12, 0.08), (0.10, 0.06), (0.08, 0.08)]:
        bl = (1 - wa - wb) * rd13 + wa * axA + wb * axBP
        mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
        print(f"  d13 + {wa:.2f}*A + {wb:.2f}*BP: mF1={mf:.4f} ({mf-base:+.4f})", flush=True)
