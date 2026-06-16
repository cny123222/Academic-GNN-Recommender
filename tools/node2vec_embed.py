"""node2vec structural paper embeddings (PyG, GPU) -> decorrelated thin-region signal.

Trains random-walk skip-gram embeddings on the paper-citation graph (unsupervised,
transferable), then scores Score(a,p)=max cosine between p and author's refs in
node2vec space. Measures region AUC, correlation vs CNS, and rank-blend held-out
macro-F1. Saves embeddings + board-test struct_max scores for a submission build.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict

import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                                # noqa: E402
from src.splits import NegativeSampler                       # noqa: E402
from src.metrics import ranking_metrics, thresholded_metrics, threshold_for_pos_rate  # noqa: E402
from tools.eval_fusion_holdout import three_way_split        # noqa: E402


def arg(flag, d):
    return type(d)(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else d


DIM = arg("--dim", 128)
EPOCHS = arg("--epochs", 5)
WL = arg("--walk-length", 20)
OUT = arg("--out", "outputs/scores/n2v_paper_emb.npy")
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
raw = load_raw()
A, P = raw.num_authors, raw.num_papers
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)

WPN = arg("--walks-per-node", 6)
WIN = 5
cit = np.asarray(raw.citation).astype(np.int64)
# symmetric CSR neighbor structure
import scipy.sparse as ssp
r = np.concatenate([cit[:, 0], cit[:, 1]])
c = np.concatenate([cit[:, 1], cit[:, 0]])
G = ssp.coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(P, P)).tocsr()
G.sum_duplicates()
indptr = torch.tensor(G.indptr, dtype=torch.long, device=dev)
indices = torch.tensor(G.indices, dtype=torch.long, device=dev)
deg = (indptr[1:] - indptr[:-1]).clamp(min=0)
has_nbr = deg > 0
print(f"DeepWalk: P={P} edges={len(G.indices)} isolated={int((~has_nbr).sum())} "
      f"dim={DIM} wpn={WPN} wl={WL} dev={dev} ({time.time()-t0:.0f}s)", flush=True)


@torch.no_grad()
def gen_walks(starts):
    """Vectorized uniform random walks. Isolated nodes self-loop."""
    n = starts.numel()
    walk = torch.empty(n, WL, dtype=torch.long, device=dev)
    cur = starts.clone()
    walk[:, 0] = cur
    for t in range(1, WL):
        d = deg[cur]
        safe = d.clamp(min=1)
        off = (torch.rand(n, device=dev) * safe).long()
        nxt = indices[indptr[cur] + off]
        nxt = torch.where(d > 0, nxt, cur)            # isolated -> stay
        walk[:, t] = nxt
        cur = nxt
    return walk

# skip-gram embeddings (center + context tables) trained with negative sampling
emb = torch.nn.Embedding(P, DIM, sparse=False).to(dev)
ctx = torch.nn.Embedding(P, DIM, sparse=False).to(dev)
torch.nn.init.normal_(emb.weight, std=0.1); torch.nn.init.zeros_(ctx.weight)
opt = torch.optim.Adam(list(emb.parameters()) + list(ctx.parameters()), lr=0.01)
NEG = 5
all_nodes = torch.arange(P, device=dev)
for ep in range(EPOCHS):
    perm = all_nodes.repeat(WPN)
    perm = perm[torch.randperm(perm.numel(), device=dev)]
    tot = 0.0; nb = 0
    BS = arg("--bs", 4096)
    for s in range(0, perm.numel(), BS):
        starts = perm[s:s + BS]
        w = gen_walks(starts)                          # (B, WL)
        # build (center, context) pairs within window
        centers, contexts = [], []
        for j in range(WL):
            lo, hi = max(0, j - WIN), min(WL, j + WIN + 1)
            for k in range(lo, hi):
                if k == j:
                    continue
                centers.append(w[:, j]); contexts.append(w[:, k])
        ci = torch.cat(centers); co = torch.cat(contexts)
        ec = emb(ci); pc = ctx(co)
        pos = torch.nn.functional.logsigmoid((ec * pc).sum(1))
        neg_ids = torch.randint(0, P, (ci.numel(), NEG), device=dev)
        nc = ctx(neg_ids)
        neg = torch.nn.functional.logsigmoid(-(ec.unsqueeze(1) * nc).sum(2)).sum(1)
        loss = -(pos + neg).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item(); nb += 1
    print(f"  epoch {ep}: loss={tot/max(nb,1):.4f} ({time.time()-t0:.0f}s)", flush=True)

U = emb.weight.detach().cpu()
np.save(OUT, U.numpy().astype(np.float32))
print(f"saved embedding -> {OUT}", flush=True)
Un = torch.nn.functional.normalize(U, dim=1)

a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
aprof = torch.zeros(A, DIM)
for a, ps in a2p.items():
    aprof[a] = Un[torch.tensor(ps)].mean(0)
aprof_n = torch.nn.functional.normalize(aprof, dim=1)

sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0])
tst_neg = sampler.sample_random(tst_pos[:, 0])
pairs = np.concatenate([tst_pos, tst_neg])
y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

aa = torch.tensor(pairs[:, 0], dtype=torch.long)
pp = torch.tensor(pairs[:, 1], dtype=torch.long)
smean = (aprof_n[aa] * Un[pp]).sum(1).numpy()


def smax_fn(pr):
    out = np.zeros(len(pr))
    for j, (a, p) in enumerate(zip(pr[:, 0], pr[:, 1])):
        ps = a2p.get(int(a))
        if ps:
            out[j] = float((Un[torch.tensor(ps)] @ Un[int(p)]).max())
    return out


smax = smax_fn(pairs)

a2pset = {a: set(ps) for a, ps in a2p.items()}
pnb = defaultdict(set)
for x, yy in cit:
    pnb[int(x)].add(int(yy)); pnb[int(yy)].add(int(x))


def conn(a, p):
    rr = a2pset.get(a)
    if not rr:
        return False
    if p in rr:
        return True
    nb = pnb.get(p)
    return bool(nb) and len(rr & nb) > 0


disc = np.fromiter((not conn(int(a), int(p)) for a, p in pairs), dtype=bool, count=len(pairs))
cns = np.load("logs/cns_warm.npz")["tst"].mean(0).astype(np.float64)

print(f"\n=== region AUC (node2vec dim={DIM}) ===", flush=True)
for nm, sc in [("CNS", cns), ("n2v_mean", smean), ("n2v_max", smax)]:
    print(f"  {nm:10s}: full={ranking_metrics(y,sc)['roc_auc']:.4f} "
          f"conn={ranking_metrics(y[~disc],sc[~disc])['roc_auc']:.4f} "
          f"disc={ranking_metrics(y[disc],sc[disc])['roc_auc']:.4f}", flush=True)
print("\n=== Spearman vs CNS ===", flush=True)
for nm, sc in [("n2v_mean", smean), ("n2v_max", smax)]:
    print(f"  {nm:10s}: {np.corrcoef(rankdata(sc),rankdata(cns))[0,1]:.4f}", flush=True)


def rk(x):
    rr = np.empty(len(x)); rr[np.argsort(x)] = np.arange(len(x)); return rr / (len(x) - 1)


rcns = rk(cns)
base = thresholded_metrics(y, cns, threshold_for_pos_rate(cns, 0.4952))["macro_f1"]
print(f"\nCNS held-out macro-F1 @0.4952 = {base:.4f}", flush=True)
rmean, rmaxx = rk(smean), rk(smax)
for nm, rs in [("n2v_mean", rmean), ("n2v_max", rmaxx)]:
    for w in (0.03, 0.05, 0.08, 0.12, 0.2):
        bl = (1 - w) * rcns + w * rs
        mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
        print(f"  CNS + {w:.2f}*{nm}: macro-F1={mf:.4f} ({mf-base:+.4f})", flush=True)
# combined mean+max axis
for w in (0.08, 0.12, 0.16):
    bl = (1 - w) * rcns + w * 0.5 * (rmean + rmaxx)
    mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
    print(f"  CNS + {w:.2f}*(mean+max)/2: macro-F1={mf:.4f} ({mf-base:+.4f})", flush=True)
