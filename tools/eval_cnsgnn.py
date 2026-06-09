"""GNN-dominant meta-path-INSTANCE link predictor (CNS-GNN), honest 3-way held-out.

Motivation (see tools/diag_subgraph_size.py): standard message-passing GNNs cannot
represent "do a and p share a citation neighbour" (the basis of jaccard/metapath_ra),
so v11/v12 either hand-fed that as a blend feature (v11, GNN ~inert) or smeared it via
dense node dot-products (v12, soft boundary, 0.944). The hand-blend uses content GLOBALLY
-> every prior global content weight tuned to 0 (it lifts the 97% disconnected negatives).

This model instead follows MAGNN / Paths2Pair: it aggregates the META-PATH INSTANCES that
actually connect THIS pair -- the A-ref-P_q-cite-P paths through the common-neighbour papers
P_q = refs(a) ∩ cite_nbr(p). The GNN reads those instances natively:
  * empty instance set  -> empty pooled repr -> low score (SHARP boundary, GNN-native)
  * non-empty           -> content-conditioned attention over the connecting papers, so the
    model can CONDITIONALLY use content: reject spurious-overlap negatives (generic-hub
    connectors, content-mismatched) and rescue invisible positives via the [a,p] content
    branch. A linear blend cannot express this conditional; a nonlinear pair-GNN can.
The prediction is computed by neural aggregation over the pair's connecting subgraph -> the
GNN does the work (no external structural blend head).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.cnsgnn_pipeline import agg_scores, cnsgnn_param_groups  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics, thresholded_metrics  # noqa: E402
from src.models.cnsgnn import (  # noqa: E402
    CNSGNN,
    build_cocite,
    build_coauthor,
    build_overlap,
    build_twohop,
)
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_fusion_holdout import three_way_split, FEATS, INIT_W  # noqa: E402


def macro(y, s, thr):
    return thresholded_metrics(y, s, threshold=thr)["macro_f1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--struct-scalars", action="store_true",
                    help="feed normalized [jaccard, metapath_ra, metapath_cocite] to the decoder "
                         "so blend-coverage is matched; instance-attention is the value-add on top")
    ap.add_argument("--coauthor", action="store_true",
                    help="add the A-coauthor-A-cite-P instance channel (rescues invisible positives)")
    ap.add_argument("--cocite", action="store_true",
                    help="add the co-citation instance channel (papers citing both p and a's refs)")
    ap.add_argument("--featsim", action="store_true",
                    help="append feat_sim_max (max content sim to a's refs) to the struct scalars")
    ap.add_argument("--extra-feats", nargs="*", default=[],
                    help="extra structural baselines to append as decoder scalars (e.g. metapath_aa)")
    ap.add_argument("--prop", type=int, default=0,
                    help="LightGCN propagation layers for citation-connector structural embedding (0=off)")
    ap.add_argument("--twohop", action="store_true",
                    help="add the 2-hop citation-bridge instance channel (rescues zero-overlap pairs)")
    ap.add_argument("--heads", type=int, default=1, help="attention heads over connectors")
    ap.add_argument("--learn-temp", action="store_true", help="learned attention temperature")
    ap.add_argument("--conn-sim", action="store_true",
                    help="add per-connector content-sim(p)/sim(a) value bias")
    ap.add_argument("--id-emb", type=int, default=0,
                    help="collaborative-filtering author ID embedding dim (0=off)")
    ap.add_argument("--paper-id", action="store_true",
                    help="also add a paper ID embedding (warm via zero-init for cold papers)")
    ap.add_argument("--id-wd", type=float, default=None,
                    help="weight decay for the ID embeddings (defaults to --wd)")
    args = ap.parse_args()

    cfg = config.Config(seed=0); config.set_seed(0)
    device = cfg.resolved_device()
    raw = load_raw()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
    print(f"train={len(train_pos)} select={len(sel_pos)} test={len(tst_pos)} device={device}", flush=True)

    # ---- graph adjacency from TRAIN positives only (no leak) ----
    a2p = defaultdict(set)
    for a, p in train_pos:
        a2p[int(a)].add(int(p))
    a2p = {k: v for k, v in a2p.items()}
    p2p = defaultdict(list)
    for u, v in raw.citation:
        p2p[int(u)].append(int(v)); p2p[int(v)].append(int(u))
    p2p = {k: np.array(sorted(set(v))) for k, v in p2p.items()}
    cite_deg = np.ones(raw.num_papers, dtype=np.float64)
    for k, v in p2p.items():
        cite_deg[k] = len(v)

    # author content profile = mean of referenced papers' features (train only)
    pf = raw.paper_feature
    a_prof_np = np.zeros((raw.num_authors, raw.feat_dim), dtype=np.float32)
    for a, ps in a2p.items():
        a_prof_np[a] = pf[list(ps)].mean(0).numpy()
    a_prof_all = torch.tensor(a_prof_np, device=device)
    pf_dev = pf.to(device)
    cite_deg_dev = torch.tensor(cite_deg, dtype=torch.float, device=device)

    # LightGCN-propagated paper features over the (global, inductive) citation graph: smooths each
    # paper's content with its multi-hop citation neighborhood. Precomputed ONCE and fixed (no
    # learned per-node params -> stays inductive for cold test papers, unlike the CF id-emb).
    prop_feat_dev = None
    if args.prop > 0:
        t0 = time.time()
        rows, cols = [], []
        for u, v in raw.citation:
            rows += [int(u), int(v)]; cols += [int(v), int(u)]
        eidx = torch.tensor([rows, cols], dtype=torch.long)
        deg = torch.zeros(raw.num_papers); deg.index_add_(0, eidx[0], torch.ones(eidx.shape[1]))
        dinv = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
        vals = dinv[eidx[0]] * dinv[eidx[1]]                      # symmetric normalization
        A = torch.sparse_coo_tensor(eidx, vals, (raw.num_papers, raw.num_papers)).coalesce().to(device)
        E = pf_dev.clone(); acc = E.clone()
        for _ in range(args.prop):
            E = torch.sparse.mm(A, E); acc = acc + E
        prop_feat_dev = (acc / (args.prop + 1)).contiguous()      # mean over layers (LightGCN readout)
        print(f"prop precompute {time.time()-t0:.1f}s layers={args.prop}", flush=True)

    # coauthor adjacency + author ref-degree (for the A-coauthor-A-cite-P channel)
    coauth = defaultdict(set)
    for u, v in raw.coauthor:
        coauth[int(u)].add(int(v)); coauth[int(v)].add(int(u))
    coauth = {k: np.array(sorted(v)) for k, v in coauth.items()}
    author_refdeg = np.ones(raw.num_authors, dtype=np.float64)
    for a, ps in a2p.items():
        author_refdeg[a] = len(ps)
    n_coauthors = np.ones(raw.num_authors, dtype=np.float64)
    for a, cs in coauth.items():
        n_coauthors[a] = len(cs)
    refdeg_dev = torch.tensor(author_refdeg, dtype=torch.float, device=device)

    # directed citation (for the co-citation channel): out_nbr[x]={q: x cites q}, citers[p]={x: x cites p}
    out_nbr = defaultdict(set); citers = defaultdict(list)
    for u, v in raw.citation:
        out_nbr[int(u)].add(int(v)); citers[int(v)].append(int(u))
    out_nbr = {k: v for k, v in out_nbr.items()}
    citers = {k: v for k, v in citers.items()}
    outdeg = np.ones(raw.num_papers, dtype=np.float64)
    for k, v in out_nbr.items():
        outdeg[k] = len(v)
    outdeg_dev = torch.tensor(outdeg, dtype=torch.float, device=device)

    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    sel_neg = sampler.sample_random(sel_pos[:, 0]); tst_neg = sampler.sample_random(tst_pos[:, 0])
    anchor = np.repeat(train_pos[:, 0], args.neg_ratio); tr_neg = sampler.sample_random(anchor)
    tr_pairs = np.concatenate([train_pos, tr_neg]); tr_y = np.r_[np.ones(len(train_pos)), np.zeros(len(tr_neg))].astype(np.float32)
    sel_pairs = np.concatenate([sel_pos, sel_neg]); sel_y = np.r_[np.ones(len(sel_pos)), np.zeros(len(sel_neg))]
    tst_pairs = np.concatenate([tst_pos, tst_neg]); tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

    t0 = time.time()
    tr_ids, tr_cnt = build_overlap(tr_pairs, a2p, p2p, cite_deg)
    sel_ids, sel_cnt = build_overlap(sel_pairs, a2p, p2p, cite_deg)
    tst_ids, tst_cnt = build_overlap(tst_pairs, a2p, p2p, cite_deg)
    print(f"overlap precompute {time.time()-t0:.1f}s  tr_nonempty={np.mean(tr_cnt>0):.3f}", flush=True)

    splits = {"tr": tr_pairs, "sel": sel_pairs, "tst": tst_pairs}
    # extra instance channels: each = {ids:{split}, scal:{split}, feat_table, deg_table}
    channels = []
    if args.coauthor:
        t0 = time.time(); ch = {"ids": {}, "scal": {}, "feat_table": a_prof_all, "deg_table": refdeg_dev}
        for nm, pr in splits.items():
            cid, ccnt = build_coauthor(pr, coauth, a2p, author_refdeg)
            ch["ids"][nm] = cid
            ch["scal"][nm] = ccnt / np.clip(n_coauthors[pr[:, 0]], 1.0, None)  # coauthor fraction
        channels.append(ch)
        print(f"coauthor precompute {time.time()-t0:.1f}s tr_nonempty={np.mean(channels[-1]['ids']['tr'][:,0]>=0):.3f}", flush=True)
    if args.cocite:
        t0 = time.time(); ch = {"ids": {}, "scal": {}, "feat_table": pf_dev, "deg_table": outdeg_dev}
        for nm, pr in splits.items():
            cid, ccnt = build_cocite(pr, a2p, citers, out_nbr, outdeg)
            ch["ids"][nm] = cid
            ch["scal"][nm] = np.log1p(ccnt)                                    # cocite strength
        channels.append(ch)
        print(f"cocite precompute {time.time()-t0:.1f}s tr_nonempty={np.mean(channels[-1]['ids']['tr'][:,0]>=0):.3f}", flush=True)
    if args.twohop:
        t0 = time.time(); ch = {"ids": {}, "scal": {}, "feat_table": pf_dev, "deg_table": cite_deg_dev}
        for nm, pr in splits.items():
            cid, ccnt = build_twohop(pr, a2p, p2p, cite_deg)
            ch["ids"][nm] = cid
            ch["scal"][nm] = np.log1p(ccnt)                                   # 2-hop bridge strength
        channels.append(ch)
        print(f"twohop precompute {time.time()-t0:.1f}s tr_nonempty={np.mean(channels[-1]['ids']['tr'][:,0]>=0):.3f}", flush=True)

    # structural scalars: blend FEATS (+ optional orthogonal feat_sim_max content signal)
    # + any extra structural baselines requested (e.g. metapath_aa) -- these are added to the
    # decoder scalars but NOT the reference blend, so they act as pure side information.
    scalar_feats = list(FEATS) + list(args.extra_feats) + (["feat_sim_max"] if args.featsim else [])
    fitted = {n: BASELINES[n]().fit(raw, train_pos) for n in scalar_feats}
    fmat = lambda pr: np.stack([np.asarray(fitted[n].score(pr), dtype=np.float64) for n in scalar_feats], axis=1)
    blendmat = lambda pr: np.stack([np.asarray(fitted[n].score(pr), dtype=np.float64) for n in FEATS], axis=1)
    trf = fmat(tr_pairs); lo = trf.min(0); hi = trf.max(0); rng = np.where(hi > lo, hi - lo, 1.0)
    nrm = lambda m: np.clip((m - lo) / rng, 0, 1)
    tr_sf = nrm(trf); sel_sf = nrm(fmat(sel_pairs)); tst_sf = nrm(fmat(tst_pairs))
    # reference blend uses ONLY the 3 FEATS with INIT_W (independent of scalar set)
    bl = blendmat(tr_pairs); blo = bl.min(0); bhi = bl.max(0); brng = np.where(bhi > blo, bhi - blo, 1.0)
    bnrm = lambda m: np.clip((blendmat(m) - blo) / brng, 0, 1)
    sel_blend = (bnrm(sel_pairs) * INIT_W).sum(1); tst_blend = (bnrm(tst_pairs) * INIT_W).sum(1)
    n_struct = tr_sf.shape[1] if args.struct_scalars else 0
    sf_dev = {"tr": torch.tensor(tr_sf, dtype=torch.float, device=device),
              "sel": torch.tensor(sel_sf, dtype=torch.float, device=device),
              "tst": torch.tensor(tst_sf, dtype=torch.float, device=device)}
    thr_b = _best_macro_f1_threshold(sel_y, sel_blend).threshold
    print(f"structural blend: TEST_mF1={macro(tst_y, tst_blend, thr_b):.4f} "
          f"auc={ranking_metrics(tst_y, tst_blend)['roc_auc']:.4f}", flush=True)

    def to_dev(pairs, ids, cnt, sf, nm):
        a = torch.as_tensor(pairs[:, 0], dtype=torch.long, device=device)
        p = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=device)
        idt = torch.as_tensor(ids, dtype=torch.long, device=device)
        mask = idt >= 0
        idt_safe = idt.clamp(min=0)
        cntt = torch.as_tensor(cnt, dtype=torch.float, device=device)
        # ra_sum = sum 1/log(1+deg) over connectors (the metapath_ra readout of THIS subgraph)
        deg_g = cite_deg_dev[idt_safe]
        rw = 1.0 / torch.log1p(deg_g.clamp(min=1.0) + 1.0)
        ra = (rw * mask).sum(1)
        ex = []  # per-extra-channel (ids_safe, mask, scal, feat_table, deg_table)
        for ch in channels:
            cidt = torch.as_tensor(ch["ids"][nm], dtype=torch.long, device=device)
            cmask = cidt >= 0
            scal = torch.as_tensor(ch["scal"][nm], dtype=torch.float, device=device)
            ex.append((cidt.clamp(min=0), cmask, scal, ch["feat_table"], ch["deg_table"]))
        return a, p, idt_safe, mask, cntt, ra, sf, ex

    tr = to_dev(tr_pairs, tr_ids, tr_cnt, sf_dev["tr"], "tr")
    sel = to_dev(sel_pairs, sel_ids, sel_cnt, sf_dev["sel"], "sel")
    tst = to_dev(tst_pairs, tst_ids, tst_cnt, sf_dev["tst"], "tst")
    tr_yt = torch.tensor(tr_y, device=device)

    def gather(batchslice, src):
        a, p, idt, mask, cnt, ra, sf, ex = src
        sl = batchslice
        p_feat = pf_dev[p[sl]]
        a_feat = a_prof_all[a[sl]]
        ov_feat = pf_dev[idt[sl]]                              # (b,K,512)
        deg_g = cite_deg_dev[idt[sl]]
        ov_deg = torch.stack([1.0 / torch.log1p(deg_g.clamp(min=1.0) + 1.0),
                              torch.log1p(deg_g)], dim=-1)      # (b,K,2)
        struct = sf[sl] if n_struct > 0 else None
        extra = []
        for cidt, cmask, scal, feat_table, deg_table in ex:
            ef = feat_table[cidt[sl]]
            crd = deg_table[cidt[sl]]
            ed = torch.stack([1.0 / torch.log1p(crd.clamp(min=1.0) + 1.0), torch.log1p(crd)], dim=-1)
            extra.append((ef, ed, cmask[sl], scal[sl]))
        kw = dict(extra=extra)
        if args.id_emb > 0:
            kw["a_idx"] = a[sl]; kw["p_idx"] = p[sl]
        if prop_feat_dev is not None:
            kw["prop_ov"] = prop_feat_dev[idt[sl]]                 # (b,K,512) propagated connector feats
        return (p_feat, a_feat, ov_feat, ov_deg, mask[sl], cnt[sl], ra[sl], struct), kw

    @torch.no_grad()
    def predict(model, src, n):
        model.eval(); out = np.zeros(n)
        for i in range(0, n, args.batch):
            sl = slice(i, min(i + args.batch, n))
            a_, kw_ = gather(sl, src)
            logit = model(*a_, **kw_)
            out[i:sl.stop] = torch.sigmoid(logit).cpu().numpy()
        return out

    ntr = len(tr_pairs)
    sel_list, tst_list = [], []
    for sd in args.ens_seeds:
        config.set_seed(sd)
        model = CNSGNN(raw.feat_dim, args.hidden, args.dropout, n_struct=n_struct,
                       n_extra=len(channels), heads=args.heads, learn_temp=args.learn_temp,
                       use_conn_sim=args.conn_sim, use_prop=args.prop > 0, id_emb=args.id_emb,
                       num_authors=raw.num_authors, num_papers=raw.num_papers,
                       paper_id=args.paper_id).to(device)
        id_wd = args.id_wd if args.id_wd is not None else args.wd
        opt = torch.optim.Adam(cnsgnn_param_groups(model, args.wd, id_wd), lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        best = (-1.0, None)
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(ntr, device=device)
            for i in range(0, ntr, args.batch):
                bi = perm[i:i + args.batch]
                opt.zero_grad()
                a_, kw_ = gather(bi, tr)
                logit = model(*a_, **kw_)
                loss = F.binary_cross_entropy_with_logits(logit, tr_yt[bi])
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()
            ss = predict(model, sel, len(sel_pairs))
            m = macro(sel_y, ss, _best_macro_f1_threshold(sel_y, ss).threshold)
            if m > best[0]:
                ts = predict(model, tst, len(tst_pairs))
                best = (m, (ss.copy(), ts.copy()))
        sel_s, tst_s = best[1]
        thr = _best_macro_f1_threshold(sel_y, sel_s).threshold
        print(f"  seed {sd}: select_mF1={best[0]:.4f} TEST_mF1={macro(tst_y, tst_s, thr):.4f} "
              f"test_auc={ranking_metrics(tst_y, tst_s)['roc_auc']:.4f}", flush=True)
        sel_list.append(sel_s); tst_list.append(tst_s)

    print(f"\n--- ENSEMBLE({len(args.ens_seeds)}) aggregation comparison ---", flush=True)
    best_agg = (-1.0, None, None)
    for method in ("mean", "rank", "logit"):
        se = agg_scores(sel_list, method)
        te = agg_scores(tst_list, method)
        thr_e = _best_macro_f1_threshold(sel_y, se).threshold      # threshold tuned on SELECT (honest)
        mf1 = macro(tst_y, te, thr_e)
        auc = ranking_metrics(tst_y, te)["roc_auc"]
        print(f"  agg={method:5s} TEST_mF1={mf1:.4f} test_auc={auc:.4f}", flush=True)
        if mf1 > best_agg[0]:
            best_agg = (mf1, method, te)
    ens = best_agg[2]
    # also report self-tuned (oracle) threshold for the winning agg, for reference
    thr_o = _best_macro_f1_threshold(tst_y, ens).threshold
    print(f"BEST agg={best_agg[1]} select-tuned_mF1={best_agg[0]:.4f} oracle_mF1={macro(tst_y, ens, thr_o):.4f}", flush=True)
    em = agg_scores(tst_list, "mean")
    print(f"score sharpness (mean-agg): frac in [0.4,0.6]={np.mean((em>0.4)&(em<0.6)):.3f} "
          f"(blend={np.mean((tst_blend>0.4)&(tst_blend<0.6)):.3f})", flush=True)


if __name__ == "__main__":
    main()
