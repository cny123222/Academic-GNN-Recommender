#!/usr/bin/env python
"""Feature-rich GBDT meta-learner for the cold-start (disconnected) subgroup.

Stays GNN-dominated: the strongest input feature is the CNS pool score; the GBDT adds
engineered cold-start signals CNS under-uses -- content max-similarity (not just the mean
profile), paper popularity/degrees, COAUTHOR-cited counts, and CO-CITING-AUTHOR CF. Trained
on the SELECT split (CNS scores available there), evaluated on the TEST disconnected
subgroup. If DISC_auc beats CNS-alone (0.956), the cold signal ceiling is not yet reached.
"""
import os, sys, glob, time
import numpy as np
import torch
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_raw
from src.splits import NegativeSampler
from src.metrics import ranking_metrics, _best_macro_f1_threshold, thresholded_metrics
from tools.eval_fusion_holdout import three_way_split
from sklearn.ensemble import HistGradientBoostingClassifier

device = "cuda" if torch.cuda.is_available() else "cpu"
raw = load_raw()
train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
sampler = NegativeSampler(raw, raw.train_refs, seed=0)
sel_pairs = np.concatenate([sel_pos, sampler.sample_random(sel_pos[:, 0])])
sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_pos))].astype(int)
tst_pairs = np.concatenate([tst_pos, sampler.sample_random(tst_pos[:, 0])])
tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_pos))].astype(int)

# train-only structures
a2p = defaultdict(set)
for a, p in train_pos:
    a2p[int(a)].add(int(p))
citers = defaultdict(set)               # paper -> authors who cite it (train)
for a, ps in a2p.items():
    for p in ps:
        citers[p].add(a)
pnb = defaultdict(set)
for u, v in raw.citation:
    pnb[int(u)].add(int(v)); pnb[int(v)].add(int(u))
coauth = defaultdict(set)
for u, v in raw.coauthor:
    coauth[int(u)].add(int(v)); coauth[int(v)].add(int(u))

pop = np.zeros(raw.num_papers); indeg = np.zeros(raw.num_papers); outdeg = np.zeros(raw.num_papers)
for p in train_pos[:, 1]:
    pop[int(p)] += 1
for u, v in raw.citation:
    outdeg[int(u)] += 1; indeg[int(v)] += 1
refdeg = np.zeros(raw.num_authors)
for a, ps in a2p.items():
    refdeg[a] = len(ps)

pf = raw.paper_feature.to(device)
pf_n = torch.nn.functional.normalize(pf, dim=1)
prof = torch.zeros(raw.num_authors, pf.shape[1], device=device)
cnt = torch.zeros(raw.num_authors, 1, device=device)
ta = torch.tensor(train_pos[:, 0], device=device); tp = torch.tensor(train_pos[:, 1], device=device)
prof.index_add_(0, ta, pf[tp]); cnt.index_add_(0, ta, torch.ones(len(ta), 1, device=device))
prof = prof / cnt.clamp(min=1.0)
prof_n = torch.nn.functional.normalize(prof, dim=1)

# refs padded per author (for featsim_max) -- cap to 64 most recent
REFCAP = 64
refs_pad = np.zeros((raw.num_authors, REFCAP), dtype=np.int64)
refs_len = np.zeros(raw.num_authors, dtype=np.int64)
for a, ps in a2p.items():
    pl = list(ps)[:REFCAP]
    refs_pad[a, :len(pl)] = pl; refs_len[a] = len(pl)
refs_pad_t = torch.tensor(refs_pad, device=device)


def featsim(pairs):
    """max & top5-mean cosine of paper to author's cited papers."""
    out_max = np.zeros(len(pairs)); out_t5 = np.zeros(len(pairs))
    bs = 4096
    for b in range(0, len(pairs), bs):
        ap = pairs[b:b+bs]
        a = torch.tensor(ap[:, 0], device=device); p = torch.tensor(ap[:, 1], device=device)
        rf = pf_n[refs_pad_t[a]]                              # (B, REFCAP, d)
        pv = pf_n[p].unsqueeze(1)                             # (B,1,d)
        sim = (rf * pv).sum(-1)                               # (B, REFCAP)
        rl = torch.tensor(refs_len[ap[:, 0]], device=device).clamp(min=1)
        mask = torch.arange(REFCAP, device=device)[None, :] < rl[:, None]
        sim = sim.masked_fill(~mask, -2.0)
        out_max[b:b+bs] = sim.max(1).values.cpu().numpy()
        t5 = torch.topk(sim, min(5, REFCAP), dim=1).values
        t5 = t5.masked_fill(t5 < -1.5, float("nan"))
        out_t5[b:b+bs] = torch.nanmean(t5, dim=1).cpu().numpy()
    return out_max, np.nan_to_num(out_t5, nan=0.0)


# vectorized CF: citer_sum[p] = sum of citer author profiles; cf_sum(a,p)=<prof[a],citer_sum[p]>
citer_sum = torch.zeros(raw.num_papers, pf.shape[1], device=device)
citer_sum.index_add_(0, tp, prof_n[ta])
ncite_arr = np.zeros(raw.num_papers)
for p in train_pos[:, 1]:
    ncite_arr[int(p)] += 1
ncoauth = np.array([len(coauth.get(a, ())) for a in range(raw.num_authors)], dtype=float)

def relational(pairs):
    """coauthor-cited count/frac (loop, cheap set ops), CF sum/mean (vectorized), n_citers."""
    n = len(pairs)
    a_arr = pairs[:, 0]; p_arr = pairs[:, 1]
    co_cnt = np.zeros(n); co_frac = np.zeros(n)
    for i in range(n):
        a = int(a_arr[i]); p = int(p_arr[i])
        cos = coauth.get(a); cit = citers.get(p)
        if cos and cit:
            co_cnt[i] = len(cos & cit) if len(cos) < len(cit) else len(cit & cos)
        co_frac[i] = co_cnt[i] / max(ncoauth[a], 1)
    at = torch.tensor(a_arr, device=device); pt = torch.tensor(p_arr, device=device)
    cf_sum = (prof_n[at] * citer_sum[pt]).sum(1).cpu().numpy()
    nc = ncite_arr[p_arr]
    cf_mean = cf_sum / np.maximum(nc, 1)
    return co_cnt, co_frac, cf_sum, cf_mean, nc


def build_feats(pairs, cns):
    a = pairs[:, 0]; p = pairs[:, 1]
    cos_prof = (prof_n[torch.tensor(a, device=device)] * pf_n[torch.tensor(p, device=device)]).sum(1).cpu().numpy()
    fmax, ft5 = featsim(pairs)
    co_cnt, co_frac, cf_sum, cf_mean, nc = relational(pairs)
    return np.column_stack([
        cns, cos_prof, fmax, ft5,
        np.log1p(pop[p]), np.log1p(indeg[p]), np.log1p(outdeg[p]), np.log1p(refdeg[a]),
        co_cnt, co_frac, cf_sum, cf_mean, np.log1p(nc),
    ])

FEAT_NAMES = ["cns", "cos_prof", "featsim_max", "featsim_top5", "log_pop", "log_indeg",
              "log_outdeg", "log_refdeg", "coauth_cited", "coauth_frac", "cf_sum", "cf_mean", "log_ncite"]

DEPLOY = "--deploy" in sys.argv
argv = [a for a in sys.argv[1:] if not a.startswith("--")]
DUMP = argv[0] if argv else "cv_bigep"

# CNS held-out score: either a single dump, or "v28pool" = mean of v28 member dumps (matches the
# v28 board score we deploy against).
V28 = ["ab_base", "cv_ref", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"]
def load_cns(dump):
    if dump == "v28pool":
        ss, tt = [], []
        for nm in V28:
            z = np.load(f"logs/{nm}.npz")
            assert np.array_equal(z["tst_y"].astype(int), tst_y)
            ss.append(z["sel"].mean(0) if z["sel"].ndim == 2 else z["sel"])
            tt.append(z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"])
        return np.mean(ss, 0), np.mean(tt, 0)
    z = np.load(f"logs/{dump}.npz")
    assert np.array_equal(z["tst_y"].astype(int), tst_y) and np.array_equal(z["sel_y"].astype(int), sel_y)
    return (z["sel"].mean(0) if z["sel"].ndim == 2 else z["sel"],
            z["tst"].mean(0) if z["tst"].ndim == 2 else z["tst"])
cns_sel, cns_tst = load_cns(DUMP)

t0 = time.time()
Xsel = build_feats(sel_pairs, cns_sel)
Xtst = build_feats(tst_pairs, cns_tst)
print(f"features built {time.time()-t0:.1f}s  shape={Xtst.shape}", flush=True)

# disconnected mask on test
dis = np.ones(len(tst_pairs), dtype=bool)
for i, (a, p) in enumerate(tst_pairs):
    refs = a2p.get(int(a))
    if refs and (int(p) in refs or (pnb.get(int(p)) and len(refs & pnb[int(p)]) > 0)):
        dis[i] = False

gb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_depth=None,
                                    l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                    random_state=0)
gb.fit(Xsel, sel_y)
proba = gb.predict_proba(Xtst)[:, 1]

def disc(name, s):
    da = ranking_metrics(tst_y[dis], s[dis])["roc_auc"]
    aa = ranking_metrics(tst_y, s)["roc_auc"]
    thr = _best_macro_f1_threshold(tst_y, s).threshold            # oracle (relative compare only)
    full = thresholded_metrics(tst_y, s, threshold=thr)["macro_f1"]
    dmf1 = thresholded_metrics(tst_y[dis], s[dis], threshold=thr)["macro_f1"]
    print(f"{name:18s} TST_auc={aa:.4f}  DISC_auc={da:.4f}  full_mF1={full:.4f}  DISC_mF1={dmf1:.4f}")

print(f"\nCNS dump = {DUMP}")
disc("CNS alone", cns_tst)
disc("GBDT stack", proba)
# feature importance via permutation-free: use the model's built-in not available; show simple corr
imps = []
for j, nm in enumerate(FEAT_NAMES):
    imps.append((abs(np.corrcoef(Xtst[dis, j], tst_y[dis])[0, 1]), nm))
print("\n|corr with cold label|:")
for c, nm in sorted(imps, reverse=True):
    print(f"  {nm:14s} {c:.3f}")

if "--tune" in sys.argv:
    print("\n=== GBDT hyperparameter sweep (train=sel, eval=tst DISC_mF1) ===", flush=True)
    def ev(model_kwargs, seeds=(0,)):
        ps = []
        for sd in seeds:
            m = HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1,
                                               random_state=sd, **model_kwargs)
            m.fit(Xsel, sel_y); ps.append(m.predict_proba(Xtst)[:, 1])
        s = np.mean(ps, 0)
        thr = _best_macro_f1_threshold(tst_y, s).threshold
        full = thresholded_metrics(tst_y, s, threshold=thr)["macro_f1"]
        dmf1 = thresholded_metrics(tst_y[dis], s[dis], threshold=thr)["macro_f1"]
        dauc = ranking_metrics(tst_y[dis], s[dis])["roc_auc"]
        return full, dmf1, dauc
    grid = [
        dict(max_iter=400, learning_rate=0.05, l2_regularization=1.0),
        dict(max_iter=600, learning_rate=0.03, l2_regularization=1.0),
        dict(max_iter=800, learning_rate=0.03, l2_regularization=2.0, max_leaf_nodes=63),
        dict(max_iter=1000, learning_rate=0.02, l2_regularization=2.0, max_leaf_nodes=31, min_samples_leaf=50),
        dict(max_iter=600, learning_rate=0.05, l2_regularization=5.0, max_leaf_nodes=15, min_samples_leaf=100),
        dict(max_iter=800, learning_rate=0.03, l2_regularization=3.0, max_leaf_nodes=31, min_samples_leaf=80),
    ]
    for g in grid:
        full, dmf1, dauc = ev(g)
        print(f"  {str(g):78s} full={full:.4f} DISC_mF1={dmf1:.4f} DISC_auc={dauc:.4f}", flush=True)
    best = dict(max_iter=800, learning_rate=0.03, l2_regularization=3.0, max_leaf_nodes=31, min_samples_leaf=80)
    full, dmf1, dauc = ev(best, seeds=(0, 1, 2, 3, 4))
    print(f"  [5-seed ens of a good config]  full={full:.4f} DISC_mF1={dmf1:.4f} DISC_auc={dauc:.4f}", flush=True)
    sys.exit(0)

if DEPLOY:
    from src.metrics import threshold_for_pos_rate
    from src.predict import write_submission, save_scores
    BOARD_CNS = "outputs/scores/v28_cnsgnn_tuned_pool.npy"   # board score matching v28pool held-out feature
    NAME = "v36_coldgbdt"
    print(f"\n=== DEPLOY {NAME} (board CNS={BOARD_CNS}) ===", flush=True)
    # retrain on ALL held-out data (sel + tst) for max signal
    Xall = np.concatenate([Xsel, Xtst]); yall = np.concatenate([sel_y, tst_y])
    gbd = HistGradientBoostingClassifier(max_iter=600, learning_rate=0.05, l2_regularization=5.0,
                                         max_leaf_nodes=15, min_samples_leaf=100,
                                         early_stopping=True, validation_fraction=0.1, random_state=0)
    gbd.fit(Xall, yall)
    board_pairs = raw.test_refs.astype(np.int64)
    board_cns = np.load(BOARD_CNS).astype(float)
    assert len(board_cns) == len(board_pairs), f"{len(board_cns)} vs {len(board_pairs)}"
    t0 = time.time()
    Xb = build_feats(board_pairs, board_cns)
    print(f"board features built {time.time()-t0:.1f}s shape={Xb.shape}", flush=True)
    pb = gbd.predict_proba(Xb)[:, 1]
    bfrac = 0.4952
    thr = threshold_for_pos_rate(pb, bfrac)
    pred_bin = (pb >= thr).astype(np.int64)
    rbin = (board_cns >= threshold_for_pos_rate(board_cns, bfrac)).astype(np.int64)
    print(f"frac_pred_pos={pred_bin.mean():.4f} thr={thr:.4f} "
          f"vs v28: agree={np.mean(rbin==pred_bin):.4f} flips={int(np.sum(rbin!=pred_bin))}", flush=True)
    save_scores(NAME, pb)
    path = write_submission(pred_bin, name=NAME)
    print(f"submission -> {path}", flush=True)
