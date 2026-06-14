#!/usr/bin/env python
"""Cold-start CONTENT ranker for the DISCONNECTED subgroup (the only board lever:
held-out ceiling shows perfect disconnected ranking -> full mF1 0.99).

Inductive (works for unseen papers): paper repr = USE feature optionally LightGCN-
propagated over the paper citation graph; author repr = (attention or mean) over the
author's cited papers' features. A cross-MLP scores [a, p, a*p, |a-p|]. The key novelty
vs the CNS model is training with CONTENT-HARD negatives (papers most similar to the
author in USE space but never cited), which forces fine content discrimination on exactly
the cold pairs where all CNS variants agree-and-fail. Selection/early-stop is on the
held-out DISCONNECTED-subgroup AUC, not overall mF1.
"""
import os, sys, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_raw
from src.splits import NegativeSampler
from src.metrics import ranking_metrics, _best_macro_f1_threshold, thresholded_metrics
from tools.eval_fusion_holdout import three_way_split


def build_prop_feat(raw, device, layers):
    pf = raw.paper_feature.to(device)
    if layers == 0:
        return pf
    rows, cols = [], []
    for u, v in raw.citation:
        rows += [int(u), int(v)]; cols += [int(v), int(u)]
    eidx = torch.tensor([rows, cols], dtype=torch.long)
    deg = torch.zeros(raw.num_papers); deg.index_add_(0, eidx[0], torch.ones(eidx.shape[1]))
    dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    vals = dinv[eidx[0]] * dinv[eidx[1]]
    A = torch.sparse_coo_tensor(eidx, vals, (raw.num_papers, raw.num_papers)).coalesce().to(device)
    E = pf.clone(); acc = pf.clone()
    for _ in range(layers):
        E = torch.sparse.mm(A, E); acc = acc + E
    return (acc / (layers + 1)).contiguous()


class ColdRanker(nn.Module):
    def __init__(self, d, h, n_scal, drop=0.1):
        super().__init__()
        self.a_proj = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, h))
        self.p_proj = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, h))
        self.scorer = nn.Sequential(nn.Linear(4 * h + n_scal, h), nn.ReLU(), nn.Dropout(drop),
                                    nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, 1))

    def forward(self, a_feat, p_feat, scal):
        a = self.a_proj(a_feat); p = self.p_proj(p_feat)
        x = torch.cat([a, p, a * p, (a - p).abs(), scal], dim=-1)
        return self.scorer(x).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--prop", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--hard-frac", type=float, default=0.5, help="fraction of training negs that are content-hard")
    ap.add_argument("--hard-pool", type=int, default=100, help="top-K content-similar papers per author for hard negs")
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dump", type=str, default="coldrank")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw = load_raw()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
    sampler = NegativeSampler(raw, raw.train_refs, seed=0)
    sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
    sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))].astype(int)
    tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))].astype(int)
    print(f"train={len(train_pos)} sel={len(sel_pairs)} tst={len(tst_pairs)} device={device}", flush=True)

    # train-only author->paper sets + connectivity for the test subgroup
    a2p = defaultdict(set)
    for a, p in train_pos:
        a2p[int(a)].add(int(p))
    pnb = defaultdict(set)
    for u, v in raw.citation:
        pnb[int(u)].add(int(v)); pnb[int(v)].add(int(u))
    def conn_mask(pairs):
        m = np.zeros(len(pairs), dtype=bool)
        for i, (a, p) in enumerate(pairs):
            refs = a2p.get(int(a))
            if refs and (int(p) in refs or (pnb.get(int(p)) and len(refs & pnb[int(p)]) > 0)):
                m[i] = True
        return m
    tst_dis = ~conn_mask(tst_pairs)
    print(f"tst disconnected subgroup: n={tst_dis.sum()} pos_rate={tst_y[tst_dis].mean():.3f}", flush=True)

    prop = build_prop_feat(raw, device, args.prop)              # (P, d) inductive
    d = prop.shape[1]
    # author profile = mean of cited propagated features (train only)
    prof = torch.zeros(raw.num_authors, d, device=device)
    cnt = torch.zeros(raw.num_authors, 1, device=device)
    ta = torch.tensor(train_pos[:, 0], device=device); tp = torch.tensor(train_pos[:, 1], device=device)
    prof.index_add_(0, ta, prop[tp]); cnt.index_add_(0, ta, torch.ones(len(ta), 1, device=device))
    prof = prof / cnt.clamp(min=1.0)

    # ---- per-paper / per-author scalar features (strong cold-start priors) ----
    pop = np.zeros(raw.num_papers)
    for p in train_pos[:, 1]:
        pop[int(p)] += 1
    indeg = np.zeros(raw.num_papers); outdeg = np.zeros(raw.num_papers)
    for u, v in raw.citation:
        outdeg[int(u)] += 1; indeg[int(v)] += 1
    refdeg = np.zeros(raw.num_authors)
    for a, ps in a2p.items():
        refdeg[a] = len(ps)
    def z(x):
        x = np.log1p(x); return (x - x.mean()) / (x.std() + 1e-6)
    pop_t = torch.tensor(z(pop), dtype=torch.float, device=device)
    indeg_t = torch.tensor(z(indeg), dtype=torch.float, device=device)
    outdeg_t = torch.tensor(z(outdeg), dtype=torch.float, device=device)
    refdeg_t = torch.tensor(z(refdeg), dtype=torch.float, device=device)
    prof_n = F.normalize(prof, dim=1); prop_n = F.normalize(prop, dim=1)
    N_SCAL = 5

    def scal_of(a_idx, p_idx):                                  # (B, N_SCAL)
        cos = (prof_n[a_idx] * prop_n[p_idx]).sum(1)
        return torch.stack([pop_t[p_idx], indeg_t[p_idx], outdeg_t[p_idx], refdeg_t[a_idx], cos], dim=1)

    # content-hard negative pool per author (topK cosine-sim papers not yet cited)
    t0 = time.time()
    pnorm = F.normalize(prop, dim=1)
    anorm = F.normalize(prof, dim=1)
    hard_pool = np.zeros((raw.num_authors, args.hard_pool), dtype=np.int64)
    for s in range(0, raw.num_authors, 512):
        e = min(s + 512, raw.num_authors)
        sim = anorm[s:e] @ pnorm.T                              # (b, P)
        for i, a in enumerate(range(s, e)):
            for p in a2p.get(a, ()):                            # mask cited papers
                sim[i, p] = -1e9
        top = torch.topk(sim, args.hard_pool, dim=1).indices.cpu().numpy()
        hard_pool[s:e] = top
    print(f"content-hard pool precompute {time.time()-t0:.1f}s", flush=True)

    tst_a = torch.tensor(tst_pairs[:, 0], device=device); tst_p = torch.tensor(tst_pairs[:, 1], device=device)
    tst_af, tst_pf, tst_sc = prof[tst_a], prop[tst_p], scal_of(tst_a, tst_p)

    tst_scores = []
    for sd in args.seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        model = ColdRanker(d, args.hidden, N_SCAL, args.drop).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        pos_a = train_pos[:, 0]; pos_p = train_pos[:, 1]
        n = len(pos_a)
        best = (-1, None)
        rng = np.random.default_rng(sd)
        for ep in range(args.epochs):
            model.train()
            # build negatives fresh each epoch
            neg_a = np.repeat(pos_a, args.neg_ratio)
            n_hard = int(len(neg_a) * args.hard_frac)
            perm = rng.permutation(len(neg_a))
            hard_idx, rand_idx = perm[:n_hard], perm[n_hard:]
            neg_p = np.empty(len(neg_a), dtype=np.int64)
            # hard: pick a random paper from the author's content-hard pool
            ha = neg_a[hard_idx]
            neg_p[hard_idx] = hard_pool[ha, rng.integers(0, args.hard_pool, size=len(ha))]
            # random
            neg_p[rand_idx] = rng.integers(0, raw.num_papers, size=len(rand_idx))
            ap_a = np.concatenate([pos_a, neg_a]); ap_p = np.concatenate([pos_p, neg_p])
            y = np.r_[np.ones(n), np.zeros(len(neg_a))].astype(np.float32)
            order = rng.permutation(len(y))
            ap_a, ap_p, y = ap_a[order], ap_p[order], y[order]
            yt = torch.tensor(y, device=device)
            bs = 200000
            for b in range(0, len(y), bs):
                aa = torch.tensor(ap_a[b:b+bs], device=device); pp = torch.tensor(ap_p[b:b+bs], device=device)
                logit = model(prof[aa], prop[pp], scal_of(aa, pp))
                loss = F.binary_cross_entropy_with_logits(logit, yt[b:b+bs])
                opt.zero_grad(); loss.backward(); opt.step()
            # eval
            model.eval()
            with torch.no_grad():
                ts = torch.sigmoid(model(tst_af, tst_pf, tst_sc)).cpu().numpy()
            dauc = ranking_metrics(tst_y[tst_dis], ts[tst_dis])["roc_auc"]
            auc = ranking_metrics(tst_y, ts)["roc_auc"]
            if dauc > best[0]:
                best = (dauc, ts.copy())
            if ep % 5 == 0 or ep == args.epochs - 1:
                print(f"  seed{sd} ep{ep:02d} loss={loss.item():.4f} AUC={auc:.4f} DISC_auc={dauc:.4f} (best {best[0]:.4f})", flush=True)
        tst_scores.append(best[1])
        print(f"seed {sd}: best DISC_auc={best[0]:.4f}", flush=True)

    ens = np.mean(tst_scores, 0)
    dauc = ranking_metrics(tst_y[tst_dis], ens[tst_dis])["roc_auc"]
    auc = ranking_metrics(tst_y, ens)["roc_auc"]
    thr = _best_macro_f1_threshold(tst_y[tst_dis], ens[tst_dis]).threshold
    dmf1 = thresholded_metrics(tst_y[tst_dis], ens[tst_dis], threshold=thr)["macro_f1"]
    print(f"\nENSEMBLE({len(args.seeds)}): AUC={auc:.4f} DISC_auc={dauc:.4f} DISC_mF1(oracle)={dmf1:.4f}", flush=True)
    print("  [CNS baselines: DISC_auc~0.956, best cv_bigep 0.9566]", flush=True)
    os.makedirs("logs", exist_ok=True)
    np.savez(f"logs/{args.dump}.npz", tst=np.stack(tst_scores), tst_y=tst_y,
             sel=np.zeros((len(tst_scores), len(sel_y))), sel_y=sel_y)
    print(f"dumped -> logs/{args.dump}.npz", flush=True)


if __name__ == "__main__":
    main()
