"""Second decorrelated axis: node2vec on the AUTHOR-CO-REFERENCE paper graph.

Axis A (have): node2vec on paper-paper CITATION graph (papers that cite each other).
Axis B (new):  node2vec on paper-paper CO-REFERENCE graph -- papers linked if cited
               by the SAME author(s) (collaborative-filtering structure). B = R^T R
               over the author x paper matrix, thresholded. Orthogonal to A.

Validates on d13's own held-out (board-proven ruler): d13 + wA*A + wB*B grid.
Saves axis-B embeddings for the board build.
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


DIM = arg("--dim", 192)
EPOCHS = arg("--epochs", 10)
WL = arg("--walk-length", 16)
WPN = arg("--walks-per-node", 8)
MINCO = arg("--min-co", 2)
WIN = 5
NEG = 5
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
raw = load_raw()
A, P = raw.num_authors, raw.num_papers
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)

# --- build co-reference paper graph B = R^T R (author co-citation), leak-safe (train_pos only) ---
rows = train_pos[:, 0].astype(np.int64)
cols = train_pos[:, 1].astype(np.int64)
R = ssp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(A, P))
B = (R.T @ R).tocoo()
keep = (B.row != B.col) & (B.data >= MINCO)
br, bc = B.row[keep], B.col[keep]
print(f"co-ref graph: nnz(>= {MINCO})={len(br)} ({time.time()-t0:.0f}s)", flush=True)


def deepwalk(edge_rows, edge_cols, nnodes, tag):
    G = ssp.csr_matrix((np.ones(len(edge_rows), np.int8), (edge_rows, edge_cols)), shape=(nnodes, nnodes))
    G = G + G.T
    G.data[:] = 1
    G = G.tocsr()
    indptr = torch.tensor(G.indptr, dtype=torch.long, device=dev)
    indices = torch.tensor(G.indices, dtype=torch.long, device=dev)
    deg = (indptr[1:] - indptr[:-1]).clamp(min=0)

    @torch.no_grad()
    def gen(starts):
        n = starts.numel(); walk = torch.empty(n, WL, dtype=torch.long, device=dev); cur = starts.clone()
        walk[:, 0] = cur
        for t in range(1, WL):
            d = deg[cur]; off = (torch.rand(n, device=dev) * d.clamp(min=1)).long()
            nxt = indices[indptr[cur] + off]
            cur = torch.where(d > 0, nxt, cur); walk[:, t] = cur
        return walk

    emb = torch.nn.Embedding(nnodes, DIM).to(dev); ctx = torch.nn.Embedding(nnodes, DIM).to(dev)
    torch.nn.init.normal_(emb.weight, std=0.1); torch.nn.init.zeros_(ctx.weight)
    opt = torch.optim.Adam(list(emb.parameters()) + list(ctx.parameters()), lr=0.01)
    alln = torch.arange(nnodes, device=dev)
    for ep in range(EPOCHS):
        perm = alln.repeat(WPN); perm = perm[torch.randperm(perm.numel(), device=dev)]
        tot = 0.0; nb = 0
        for s in range(0, perm.numel(), 4096):
            w = gen(perm[s:s + 4096]); ce, co = [], []
            for j in range(WL):
                for k in range(max(0, j - WIN), min(WL, j + WIN + 1)):
                    if k != j:
                        ce.append(w[:, j]); co.append(w[:, k])
            ci = torch.cat(ce); cc = torch.cat(co); ec = emb(ci); pc = ctx(cc)
            pos = torch.nn.functional.logsigmoid((ec * pc).sum(1))
            ng = ctx(torch.randint(0, nnodes, (ci.numel(), NEG), device=dev))
            neg = torch.nn.functional.logsigmoid(-(ec.unsqueeze(1) * ng).sum(2)).sum(1)
            loss = -(pos + neg).mean(); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        print(f"  [{tag}] epoch {ep}: loss={tot/max(nb,1):.4f} ({time.time()-t0:.0f}s)", flush=True)
    return emb.weight.detach().cpu()


torch.manual_seed(0)
UB = deepwalk(br, bc, P, "coref")
np.save("outputs/scores/n2v_coref_emb.npy", UB.numpy().astype(np.float32))

# --- held-out pairs + d13 baseline ---
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
pairs = np.concatenate([tst_pos, tst_neg]); y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
d = np.load("logs/d13_pure_hold.npz"); assert np.array_equal(d["tst_y"].astype(int), y)
d13 = d["tst"].mean(0).astype(np.float64)

a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))


def axis_scores(U):
    Un = torch.nn.functional.normalize(torch.tensor(U), dim=1)
    aprof = torch.zeros(A, Un.size(1))
    for a, ps in a2p.items():
        aprof[a] = Un[torch.tensor(ps)].mean(0)
    aprof_n = torch.nn.functional.normalize(aprof, dim=1)
    aa = torch.tensor(pairs[:, 0], dtype=torch.long); pp = torch.tensor(pairs[:, 1], dtype=torch.long)
    mean = (aprof_n[aa] * Un[pp]).sum(1).numpy()
    mx = np.zeros(len(pairs))
    for j, (a, p) in enumerate(zip(pairs[:, 0], pairs[:, 1])):
        ps = a2p.get(int(a))
        if ps:
            mx[j] = float((Un[torch.tensor(ps)] @ Un[int(p)]).max())
    return 0.5 * (rankdata(mean) / len(mean) + rankdata(mx) / len(mx))


UA = np.load("outputs/scores/n2v_paper_emb.npy")
axA = axis_scores(UA); axB = axis_scores(UB.numpy())


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


rd13 = rk(d13)
base = thresholded_metrics(y, d13, threshold_for_pos_rate(d13, 0.4952))["macro_f1"]
print(f"\nd13 base mF1={base:.4f}")
print(f"corr(d13,A)={np.corrcoef(rankdata(d13),rankdata(axA))[0,1]:.3f} "
      f"corr(d13,B)={np.corrcoef(rankdata(d13),rankdata(axB))[0,1]:.3f} "
      f"corr(A,B)={np.corrcoef(rankdata(axA),rankdata(axB))[0,1]:.3f}")
print(f"axisB alone AUC={ranking_metrics(y,axB)['roc_auc']:.4f}\n")
for wa in (0.0, 0.08, 0.12):
    for wb in (0.0, 0.04, 0.08, 0.12):
        if wa == 0 and wb == 0:
            continue
        bl = (1 - wa - wb) * rd13 + wa * axA + wb * axB
        mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
        print(f"  d13 + {wa:.2f}*A + {wb:.2f}*B: mF1={mf:.4f} ({mf-base:+.4f})", flush=True)
