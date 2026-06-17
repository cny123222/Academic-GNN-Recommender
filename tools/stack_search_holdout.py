"""Systematic held-out search: does adding any decorrelated member at SMALL weight
lift the current v50 pipeline (d13_pure + max-only n2v axis + fusion pool3)?
The small-weight regime avoids the v40 cross-blend overshoot. Data-driven, no submission.
"""
from __future__ import annotations
import sys, os
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, ".")
from src.data import load_raw                                       # noqa: E402
from src.splits import NegativeSampler                             # noqa: E402
from src.metrics import _best_macro_f1_threshold, thresholded_metrics, ranking_metrics  # noqa: E402
from tools.eval_fusion_holdout import three_way_split              # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))].astype(int)
tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)

U = torch.nn.functional.normalize(torch.tensor(np.load("outputs/scores/n2v_paper_emb.npy")), dim=1).to(dev)
D = U.size(1)
a2p = defaultdict(list)
for a, p in train_pos:
    a2p[int(a)].append(int(p))
aprof = torch.zeros(raw.num_authors, D)
for a, ps in a2p.items():
    aprof[a] = U[torch.tensor(ps, device=dev)].mean(0).cpu()
aprof = torch.nn.functional.normalize(aprof, dim=1).to(dev)


def oax_max(pairs):
    mx = np.zeros(len(pairs)); by = defaultdict(list)
    for i, a in enumerate(pairs[:, 0]):
        by[int(a)].append(i)
    for a, idx in by.items():
        ps = a2p.get(a)
        if not ps:
            continue
        idx = np.asarray(idx)
        mx[idx] = (U[torch.tensor(pairs[idx, 1], device=dev)] @ U[torch.tensor(ps, device=dev)].t()).max(1).values.cpu().numpy()
    return mx


def rk(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r / (len(x) - 1)


def mr(dump, key):
    return np.mean([rk(dump[key][i]) for i in range(dump[key].shape[0])], axis=0)


def load(name):
    d = np.load(f"logs/{name}.npz")
    if "tst_y" not in d.files:
        raise AssertionError(f"{name} no tst_y (keys={d.files})")
    assert np.array_equal(d["tst_y"].astype(int), tst_y), f"{name} split mismatch"
    return mr(d, "sel"), mr(d, "tst")


def rep(ssel, stst):
    thr = _best_macro_f1_threshold(sel_y, ssel).threshold
    return thresholded_metrics(tst_y, stst, thr)["macro_f1"]


# --- current v50 pipeline on held-out (ow=0.20, wp=0.45, max-only axis) ---
STRONG = os.environ.get("STRONG_BASE", "0") == "1"
d13 = np.load("logs/d13_pure_hold.npz")
assert np.array_equal(d13["tst_y"].astype(int), tst_y)
if STRONG:
    warm = np.load("logs/cns_warm.npz")
    assert np.array_equal(warm["tst_y"].astype(int), tst_y)
    d_s = 0.5 * (mr(d13, "sel") + mr(warm, "sel"))
    d_t = 0.5 * (mr(d13, "tst") + mr(warm, "tst"))
    print("[strong base = d13_pure + cns_warm rank-avg]")
else:
    d_s, d_t = mr(d13, "sel"), mr(d13, "tst")
oax_s, oax_t = rk(oax_max(sel_pairs)), rk(oax_max(tst_pairs))
cv = np.load("logs/n2vAB_n2v.npz"); mt = np.load("logs/n2vAB_meta.npz"); dp = np.load("logs/n2vAB_drop.npz")
p_s = np.mean([mr(x, "sel") for x in (cv, mt, dp)], axis=0)
p_t = np.mean([mr(x, "tst") for x in (cv, mt, dp)], axis=0)
ow, wp = 0.20, 0.45
base_s = (1 - wp) * ((1 - ow) * d_s + ow * oax_s) + wp * p_s
base_t = (1 - wp) * ((1 - ow) * d_t + ow * oax_t) + wp * p_t
m0 = rep(base_s, base_t)
print(f"v50 base (held-out)            = {m0:.4f}")
print("-" * 60)

# decorrelated candidate members (held-out dumps)
cands = ["cv_lt_heads8", "cv_ep", "cv_big", "cv_huge", "cv_deep", "cv_sem20_3", "cv_sem10_3",
         "meta3", "drop_bag3", "cv_neg4", "cv_reg", "magnn3", "hgnn_strong1"]
for name in cands:
    if not os.path.exists(f"logs/{name}.npz"):
        print(f"{name:16s} (missing)")
        continue
    try:
        c_s, c_t = load(name)
    except AssertionError as e:
        print(f"{name:16s} {e}")
        continue
    # decorrelation vs base
    corr = np.corrcoef(rk(base_t), c_t)[0, 1]
    a_solo = ranking_metrics(tst_y, c_t)["roc_auc"]
    best = (m0, 0.0)
    for w in (0.05, 0.10, 0.15, 0.20):
        m = rep((1 - w) * base_s + w * c_s, (1 - w) * base_t + w * c_t)
        if m > best[0]:
            best = (m, w)
    print(f"{name:16s} corr={corr:.3f} auc={a_solo:.4f} | best +member = {best[0]:.4f} (w={best[1]:.2f}, lift {best[0]-m0:+.4f})")
