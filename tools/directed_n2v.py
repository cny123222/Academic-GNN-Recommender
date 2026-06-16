"""Directed-citation node2vec axis -- test if citation DIRECTION adds an orthogonal
signal on top of v42 (d13 + undirected n2v), validated on the STRONG base ruler.

Builds two embeddings via directed walks: OUT (follow p->cited) and IN (follow
p<-citedby). Concatenated -> direction-aware paper embedding. Score = author
profile cosine. Checks decorrelation vs both d13 and the undirected axis, and
whether it stacks on the strong-base ruler.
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


DIM = arg("--dim", 128); EPOCHS = arg("--epochs", 8); WL = arg("--walk-length", 16)
WPN = arg("--walks-per-node", 8); WIN = 5; NEG = 5
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
raw = load_raw(); A, P = raw.num_authors, raw.num_papers
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
cit = np.asarray(raw.citation).astype(np.int64)            # u cites v (directed)


def build_csr(rows, cols):
    G = ssp.csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(P, P)); G.data[:] = 1
    return G.tocsr()


def deepwalk(G, tag):
    indptr = torch.tensor(G.indptr, dtype=torch.long, device=dev)
    indices = torch.tensor(G.indices, dtype=torch.long, device=dev)
    deg = (indptr[1:] - indptr[:-1]).clamp(min=0)

    @torch.no_grad()
    def gen(starts):
        n = starts.numel(); walk = torch.empty(n, WL, dtype=torch.long, device=dev); cur = starts.clone(); walk[:, 0] = cur
        last = indices.numel() - 1
        for t in range(1, WL):
            d = deg[cur]; off = (torch.rand(n, device=dev) * d.clamp(min=1)).long()
            idx = (indptr[cur] + off).clamp(max=last)        # guard dead-end nodes (deg=0)
            nxt = indices[idx]; cur = torch.where(d > 0, nxt, cur); walk[:, t] = cur
        return walk

    torch.manual_seed(0)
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
    print(f"  [{tag}] done ({time.time()-t0:.0f}s)", flush=True)
    return emb.weight.detach().cpu()


Uout = deepwalk(build_csr(cit[:, 0], cit[:, 1]), "out")     # follow p -> papers p cites
Uin = deepwalk(build_csr(cit[:, 1], cit[:, 0]), "in")       # follow p -> papers citing p
U = torch.cat([torch.nn.functional.normalize(Uout, dim=1),
               torch.nn.functional.normalize(Uin, dim=1)], dim=1)
Un = torch.nn.functional.normalize(U, dim=1)

sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
pairs = np.concatenate([tst_pos, tst_neg]); y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
d13s = np.load("logs/d13_pure_hold.npz"); assert np.array_equal(d13s["tst_y"].astype(int), y)
cw = np.load("logs/cns_warm.npz")
a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


def axis_of(Uemb):
    apr = torch.zeros(A, Uemb.size(1))
    for a, ps in a2p.items():
        apr[a] = Uemb[torch.tensor(ps)].mean(0)
    apr = torch.nn.functional.normalize(apr, dim=1)
    mean = (apr[torch.tensor(pairs[:, 0])] * Uemb[torch.tensor(pairs[:, 1])]).sum(1).numpy()
    mxx = np.zeros(len(pairs))
    for j, (a, p) in enumerate(zip(pairs[:, 0], pairs[:, 1])):
        ps = a2p.get(int(a))
        if ps:
            mxx[j] = float((Uemb[torch.tensor(ps)] @ Uemb[int(p)]).max())
    return 0.5 * (rk(mean) + rk(mxx))


axD = axis_of(Un)                                            # directed axis
axU = axis_of(torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1))

strong = np.mean([rk(d13s["tst"][i]) for i in range(d13s["tst"].shape[0])]
                 + [rk(cw["tst"][i]) for i in range(cw["tst"].shape[0])], axis=0)
print(f"\ndirected AUC={ranking_metrics(y,axD)['roc_auc']:.4f}  "
      f"corr(strong,D)={np.corrcoef(rankdata(strong),rankdata(axD))[0,1]:.3f}  "
      f"corr(axU,D)={np.corrcoef(rankdata(axU),rankdata(axD))[0,1]:.3f}")
rs = rk(strong)
base = thresholded_metrics(y, strong, threshold_for_pos_rate(strong, 0.4952))["macro_f1"]
print(f"strong base mF1={base:.4f}")
# v42-equivalent on strong base: strong + 0.12*axU
v42 = (1 - 0.12) * rs + 0.12 * axU
v42m = thresholded_metrics(y, v42, threshold_for_pos_rate(v42, 0.4952))["macro_f1"]
print(f"strong + 0.12*U (v42-equiv) = {v42m:.4f} ({v42m-base:+.4f})")
rv = rk(v42)
for wd in (0.04, 0.06, 0.08, 0.12):
    bl = (1 - wd) * rv + wd * axD
    mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
    print(f"  (v42) + {wd:.2f}*directed = {mf:.4f}  (vs v42 {mf-v42m:+.4f})", flush=True)
