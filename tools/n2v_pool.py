"""Seed-pool the node2vec citation axis (variance reduction) -> stronger A.

Trains K independent DeepWalk embeddings on the paper-citation graph, builds the
mean+max rank-axis for each, pools (mean rank), validates on d13's held-out vs the
single-seed axis. Saves pooled board-test axis for a v43 build if it improves.
"""
from __future__ import annotations
import sys, time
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


DIM = arg("--dim", 256); EPOCHS = arg("--epochs", 8); WL = arg("--walk-length", 16)
WPN = arg("--walks-per-node", 10); K = arg("--seeds", 5); WIN = 5; NEG = 5
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
raw = load_raw(); A, P = raw.num_authors, raw.num_papers
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)

cit = np.asarray(raw.citation).astype(np.int64)
r = np.concatenate([cit[:, 0], cit[:, 1]]); c = np.concatenate([cit[:, 1], cit[:, 0]])
G = ssp.csr_matrix((np.ones(len(r), np.int8), (r, c)), shape=(P, P)); G.data[:] = 1; G = G.tocsr()
indptr = torch.tensor(G.indptr, dtype=torch.long, device=dev)
indices = torch.tensor(G.indices, dtype=torch.long, device=dev)
deg = (indptr[1:] - indptr[:-1]).clamp(min=0)


@torch.no_grad()
def gen(starts):
    n = starts.numel(); walk = torch.empty(n, WL, dtype=torch.long, device=dev); cur = starts.clone(); walk[:, 0] = cur
    for t in range(1, WL):
        d = deg[cur]; off = (torch.rand(n, device=dev) * d.clamp(min=1)).long()
        nxt = indices[indptr[cur] + off]; cur = torch.where(d > 0, nxt, cur); walk[:, t] = cur
    return walk


def train_seed(seed):
    torch.manual_seed(seed)
    emb = torch.nn.Embedding(P, DIM).to(dev); ctx = torch.nn.Embedding(P, DIM).to(dev)
    torch.nn.init.normal_(emb.weight, std=0.1); torch.nn.init.zeros_(ctx.weight)
    opt = torch.optim.Adam(list(emb.parameters()) + list(ctx.parameters()), lr=0.01)
    alln = torch.arange(P, device=dev)
    for ep in range(EPOCHS):
        perm = alln.repeat(WPN); perm = perm[torch.randperm(perm.numel(), device=dev)]
        for s in range(0, perm.numel(), 4096):
            w = gen(perm[s:s + 4096]); ce, co = [], []
            for j in range(WL):
                for k in range(max(0, j - WIN), min(WL, j + WIN + 1)):
                    if k != j:
                        ce.append(w[:, j]); co.append(w[:, k])
            ci = torch.cat(ce); cc = torch.cat(co); ec = emb(ci); pc = ctx(cc)
            pos = torch.nn.functional.logsigmoid((ec * pc).sum(1))
            ng = ctx(torch.randint(0, P, (ci.numel(), NEG), device=dev))
            neg = torch.nn.functional.logsigmoid(-(ec.unsqueeze(1) * ng).sum(2)).sum(1)
            loss = -(pos + neg).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return emb.weight.detach().cpu()


sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
pairs = np.concatenate([tst_pos, tst_neg]); y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
d = np.load("logs/d13_pure_hold.npz"); assert np.array_equal(d["tst_y"].astype(int), y)
d13 = d["tst"].mean(0).astype(np.float64)
a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))


def rk(x):
    rr = np.empty(len(x)); rr[np.argsort(x)] = np.arange(len(x)); return rr / (len(x) - 1)


def axis(U):
    Un = torch.nn.functional.normalize(U, dim=1)
    apr = torch.zeros(A, Un.size(1))
    for a, ps in a2p.items():
        apr[a] = Un[torch.tensor(ps)].mean(0)
    apr = torch.nn.functional.normalize(apr, dim=1)
    mean = (apr[torch.tensor(pairs[:, 0])] * Un[torch.tensor(pairs[:, 1])]).sum(1).numpy()
    mx = np.zeros(len(pairs))
    for j, (a, p) in enumerate(zip(pairs[:, 0], pairs[:, 1])):
        ps = a2p.get(int(a))
        if ps:
            mx[j] = float((Un[torch.tensor(ps)] @ Un[int(p)]).max())
    return 0.5 * (rk(mean) + rk(mx))


axes = []
for sd in range(K):
    U = train_seed(sd); axes.append(axis(U))
    print(f"seed {sd} done ({time.time()-t0:.0f}s)", flush=True)
pooled = rk(np.mean(axes, axis=0))
single = axes[0]

rd13 = rk(d13)
base = thresholded_metrics(y, d13, threshold_for_pos_rate(d13, 0.4952))["macro_f1"]
print(f"\nd13 base={base:.4f}")
for nm, ax in [("single", single), (f"pool{K}", pooled)]:
    print(f"  corr(d13,{nm})={np.corrcoef(rankdata(d13),rankdata(ax))[0,1]:.3f} AUC={ranking_metrics(y,ax)['roc_auc']:.4f}")
    for w in (0.10, 0.12, 0.14, 0.16, 0.20):
        bl = (1 - w) * rd13 + w * ax
        mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
        print(f"    d13 + {w:.2f}*{nm}: {mf:.4f} ({mf-base:+.4f})", flush=True)
