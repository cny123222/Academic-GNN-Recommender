"""Test a pure-content (USE) axis on top of d13 + node2vec axis A."""
from __future__ import annotations
import sys
from collections import defaultdict
import numpy as np
import torch
from scipy.stats import rankdata

sys.path.insert(0, ".")
from src.data import load_raw                                # noqa: E402
from src.splits import NegativeSampler                       # noqa: E402
from src.metrics import thresholded_metrics, threshold_for_pos_rate, ranking_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split        # noqa: E402

raw = load_raw(); A, P = raw.num_authors, raw.num_papers
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
_ = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
pairs = np.concatenate([tst_pos, tst_neg]); y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
d = np.load("logs/d13_pure_hold.npz"); assert np.array_equal(d["tst_y"].astype(int), y)
d13 = d["tst"].mean(0).astype(np.float64)

a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


def axis_from(Uraw, with_max=True):
    Un = torch.nn.functional.normalize(torch.tensor(Uraw), dim=1)
    apr = torch.zeros(A, Un.size(1))
    for a, ps in a2p.items():
        apr[a] = Un[torch.tensor(ps)].mean(0)
    apr = torch.nn.functional.normalize(apr, dim=1)
    mean = (apr[torch.tensor(pairs[:, 0])] * Un[torch.tensor(pairs[:, 1])]).sum(1).numpy()
    if not with_max:
        return rk(mean)
    mx = np.zeros(len(pairs))
    for j, (a, p) in enumerate(zip(pairs[:, 0], pairs[:, 1])):
        ps = a2p.get(int(a))
        if ps:
            mx[j] = float((Un[torch.tensor(ps)] @ Un[int(p)]).max())
    return 0.5 * (rk(mean) + rk(mx))


axC = axis_from(raw.paper_feature.numpy())          # USE content axis
axA = axis_from(np.load("outputs/scores/n2v_paper_emb.npy"))
rd13 = rk(d13)
base = thresholded_metrics(y, d13, threshold_for_pos_rate(d13, 0.4952))["macro_f1"]
print(f"d13 base={base:.4f}")
print(f"corr(d13,C)={np.corrcoef(rankdata(d13),rankdata(axC))[0,1]:.3f} "
      f"corr(A,C)={np.corrcoef(rankdata(axA),rankdata(axC))[0,1]:.3f} "
      f"axisC AUC={ranking_metrics(y,axC)['roc_auc']:.4f}\n")
for w in (0.04, 0.08, 0.12):
    bl = (1 - w) * rd13 + w * axC
    print(f"  d13 + {w:.2f}*C: {thresholded_metrics(y,bl,threshold_for_pos_rate(bl,0.4952))['macro_f1']:.4f}", flush=True)
for wa, wc in [(0.12, 0.0), (0.12, 0.04), (0.12, 0.08), (0.10, 0.06), (0.10, 0.10)]:
    bl = (1 - wa - wc) * rd13 + wa * axA + wc * axC
    mf = thresholded_metrics(y, bl, threshold_for_pos_rate(bl, 0.4952))["macro_f1"]
    print(f"  d13 + {wa:.2f}*A + {wc:.2f}*C: mF1={mf:.4f} ({mf-base:+.4f})", flush=True)
