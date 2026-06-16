"""Test stacking the semknn axis (content-as-structure, board-confirmed positive by
the team) on top of v42 (d13 + node2vec), on the strong-base ruler.

semknn axis(a,p) = strength of a's referenced papers among p's top-K USE-embedding
neighbors (different basis: USE content vs node2vec's citation graph). If decorrelated
from BOTH d13 and node2vec and additive -> a real second axis worth a submission.
"""
from __future__ import annotations
import sys, time
from collections import defaultdict
import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                                # noqa: E402
from src.splits import NegativeSampler                       # noqa: E402
from src.metrics import thresholded_metrics, threshold_for_pos_rate, ranking_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split        # noqa: E402

KSEM = int(sys.argv[sys.argv.index("--k") + 1]) if "--k" in sys.argv else 20
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
raw = load_raw(); A, P = raw.num_authors, raw.num_papers
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
pairs = np.concatenate([tst_pos, tst_neg]); y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
d13s = np.load("logs/d13_pure_hold.npz"); assert np.array_equal(d13s["tst_y"].astype(int), y)
cw = np.load("logs/cns_warm.npz")

# top-K USE neighbors per paper (GPU)
F = torch.nn.functional.normalize(raw.paper_feature.to(dev), dim=1)
nbr = np.full((P, KSEM), -1, dtype=np.int64)
for s in range(0, P, 2048):
    e = min(s + 2048, P)
    sims = F[s:e] @ F.t()
    sims[torch.arange(e - s, device=dev), torch.arange(s, e, device=dev)] = -2.0
    nbr[s:e] = sims.topk(KSEM, dim=1).indices.cpu().numpy()
print(f"USE-kNN built ({time.time()-t0:.0f}s)", flush=True)

a2p = defaultdict(set)
for a, p in train_pos:
    a2p[int(a)].add(int(p))
sem = np.zeros(len(pairs))
for i, (a, p) in enumerate(pairs):
    Ra = a2p.get(int(a))
    if Ra:
        sem[i] = sum(1 for q in nbr[int(p)] if q >= 0 and int(q) in Ra)
print(f"semknn axis built ({time.time()-t0:.0f}s) nonzero={np.mean(sem>0):.3f}", flush=True)


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


# node2vec axis
U = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1)
apr = torch.zeros(A, U.size(1))
a2pl = {a: list(s) for a, s in a2p.items()}
for a, ps in a2pl.items():
    apr[a] = U[torch.tensor(ps)].mean(0)
apr = torch.nn.functional.normalize(apr, dim=1)
mean = (apr[torch.tensor(pairs[:, 0])] * U[torch.tensor(pairs[:, 1])]).sum(1).numpy()
mx = np.zeros(len(pairs))
for j, (a, p) in enumerate(zip(pairs[:, 0], pairs[:, 1])):
    ps = a2pl.get(int(a))
    if ps:
        mx[j] = float((U[torch.tensor(ps)] @ U[int(p)]).max())
axU = 0.5 * (rk(mean) + rk(mx))
axS = rk(sem)

strong = np.mean([rk(d13s["tst"][i]) for i in range(d13s["tst"].shape[0])]
                 + [rk(cw["tst"][i]) for i in range(cw["tst"].shape[0])], axis=0)
rs = rk(strong)
print(f"\nsemknn AUC={ranking_metrics(y,sem)['roc_auc']:.4f}  "
      f"corr(strong,S)={np.corrcoef(rankdata(strong),rankdata(sem))[0,1]:.3f}  "
      f"corr(axU,S)={np.corrcoef(rankdata(axU),rankdata(sem))[0,1]:.3f}")
base = thresholded_metrics(y, strong, threshold_for_pos_rate(strong, 0.4952))["macro_f1"]
v42 = (1 - 0.12) * rs + 0.12 * axU
v42m = thresholded_metrics(y, v42, threshold_for_pos_rate(v42, 0.4952))["macro_f1"]
print(f"strong base={base:.4f}  v42-equiv (strong+0.12U)={v42m:.4f} ({v42m-base:+.4f})\n")
rv = rk(v42)
for w in (0.03, 0.05, 0.08, 0.12):
    bl = (1 - w) * rv + w * axS
    mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
    tag = "  <-- stacks!" if mf > v42m else ""
    print(f"  v42 + {w:.2f}*semknn = {mf:.4f} (vs v42 {mf-v42m:+.4f}){tag}")
# joint retune both axes on strong base
print()
for wu, ws in [(0.12, 0.03), (0.10, 0.05), (0.10, 0.03), (0.08, 0.05)]:
    bl = (1 - wu - ws) * rs + wu * axU + ws * axS
    mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
    print(f"  strong + {wu:.2f}*U + {ws:.2f}*S = {mf:.4f} (vs v42 {mf-v42m:+.4f})")
