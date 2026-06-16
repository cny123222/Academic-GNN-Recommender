"""Train the meta-path-instance CNS-GNN and write a test submission.

Two-phase to avoid guessing the epoch budget / threshold:
  Phase A (select): hold out 10% of refs per author. Build the connector graph from the
    other 90%, train, and record the epoch E* that maximizes held-out macro-F1 and the
    positive-rate that the best threshold implies.
  Phase B (fit-all): rebuild the connector graph from ALL train refs, retrain E* epochs,
    predict the test pairs, and threshold to the Phase-A positive rate.
This is the GNN-dominant deliverable (instance attention over the connecting papers' content
on top of blend-coverage scalars; honest held-out 0.9447 single / 0.9458 3-seed ensemble).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.metrics import _best_macro_f1_threshold, thresholded_metrics, threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_cnsgnn import (CNSGNN, build_overlap, build_coauthor,  # noqa: E402
                               build_cociteauthor, build_corefpaper, build_sem_nbr,
                               build_semknn, K, KC)
from tools.eval_fusion_holdout import FEATS, INIT_W  # noqa: E402


def macro(y, s, thr):
    return thresholded_metrics(y, s, threshold=thr)["macro_f1"]


def per_author_split(refs, frac_val, seed):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for i, (a, _) in enumerate(refs):
        by[int(a)].append(i)
    sup, val = [], []
    for a, idxs in by.items():
        idxs = np.array(idxs); rng.shuffle(idxs)
        k = max(1, int(round(len(idxs) * frac_val))) if len(idxs) > 1 else 0
        val.extend(idxs[:k].tolist()); sup.extend(idxs[k:].tolist())
    return refs[np.array(sup)], refs[np.array(val)]


class Harness:
    """Holds the precomputed graph + feature pipeline for one set of support refs."""

    def __init__(self, raw, sup_refs, device, neg_ratio, seed, use_coauthor=False,
                 use_cociteauthor=False, id_emb=0, neg_seed=None, use_hypergraph=False,
                 semknn=0, semknn_cold_deg=0):
        self.raw = raw; self.device = device; self.neg_ratio = neg_ratio
        self.use_coauthor = use_coauthor
        self.use_cociteauthor = use_cociteauthor
        self.use_hypergraph = use_hypergraph
        self.semknn = semknn
        self.id_emb = id_emb
        self.sampler = NegativeSampler(raw, raw.train_refs, seed=seed)
        # bagging member: TRAINING negatives drawn from a separate stream (val negs untouched)
        self.tr_sampler = (NegativeSampler(raw, raw.train_refs, seed=neg_seed)
                           if neg_seed is not None else self.sampler)
        a2p = defaultdict(set)
        for a, p in sup_refs:
            a2p[int(a)].add(int(p))
        self.a2p = {k: v for k, v in a2p.items()}
        # inverse index paper -> authors that reference it (for the co-citing-author channel)
        p2a = defaultdict(list)
        for a, ps in self.a2p.items():
            for p in ps:
                p2a[p].append(a)
        self.p2a = {k: v for k, v in p2a.items()}
        p2p = defaultdict(list)
        for u, v in raw.citation:
            p2p[int(u)].append(int(v)); p2p[int(v)].append(int(u))
        self.p2p = {k: np.array(sorted(set(v))) for k, v in p2p.items()}
        self.cite_deg = np.ones(raw.num_papers, dtype=np.float64)
        for k, v in self.p2p.items():
            self.cite_deg[k] = len(v)
        self.cite_deg_dev = torch.tensor(self.cite_deg, dtype=torch.float, device=device)
        pf = raw.paper_feature
        a_prof = np.zeros((raw.num_authors, raw.feat_dim), dtype=np.float32)
        for a, ps in self.a2p.items():
            a_prof[a] = pf[list(ps)].mean(0).numpy()
        self.a_prof = torch.tensor(a_prof, device=device)
        self.pf_dev = pf.to(device)
        self.fitted = {n: BASELINES[n]().fit(raw, sup_refs) for n in FEATS}
        self.lo = self.hi = self.rng = None
        # coauthor channel
        coauth = defaultdict(set)
        for u, v in raw.coauthor:
            coauth[int(u)].add(int(v)); coauth[int(v)].add(int(u))
        self.coauth = {k: np.array(sorted(v)) for k, v in coauth.items()}
        self.author_refdeg = np.ones(raw.num_authors, dtype=np.float64)
        for a, ps in self.a2p.items():
            self.author_refdeg[a] = len(ps)
        self.n_coauthors = np.ones(raw.num_authors, dtype=np.float64)
        for a, cs in self.coauth.items():
            self.n_coauthors[a] = len(cs)
        self.refdeg_dev = torch.tensor(self.author_refdeg, dtype=torch.float, device=device)
        # semantic-kNN cold-start rescue channel (content-as-structure): top-Ksem USE neighbors
        self.sem_nbr = None
        if self.semknn > 0:
            cold = semknn_cold_deg if semknn_cold_deg > 0 else None
            self.sem_nbr = build_sem_nbr(raw.paper_feature, self.semknn, device,
                                         cold_deg=cold, cite_deg=self.cite_deg)

    def fmat(self, pairs):
        return np.stack([np.asarray(self.fitted[n].score(pairs), dtype=np.float64) for n in FEATS], axis=1)

    def fit_norm(self, train_pairs):
        m = self.fmat(train_pairs); self.lo = m.min(0); self.hi = m.max(0)
        self.rng = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)

    def nrm(self, pairs):
        return np.clip((self.fmat(pairs) - self.lo) / self.rng, 0, 1)

    def pack(self, pairs):
        ids, cnt = build_overlap(pairs, self.a2p, self.p2p, self.cite_deg)
        a = torch.as_tensor(pairs[:, 0], dtype=torch.long, device=self.device)
        p = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=self.device)
        idt = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        mask = idt >= 0; idt = idt.clamp(min=0)
        cntt = torch.as_tensor(cnt, dtype=torch.float, device=self.device)
        deg = self.cite_deg_dev[idt]
        ra = ((1.0 / torch.log1p(deg.clamp(min=1.0) + 1.0)) * mask).sum(1)
        sf = torch.tensor(self.nrm(pairs), dtype=torch.float, device=self.device)
        d = dict(a=a, p=p, idt=idt, mask=mask, cnt=cntt, ra=ra, sf=sf, n=len(pairs), chans=[])
        # generic extra instance channels (order MUST match eval_cnsgnn: coauthor, cociteauthor,
        # then hypergraph). Each channel carries its OWN feature/degree lookup tables so paper-typed
        # channels (hypergraph) and author-typed channels (coauthor/cociteauthor) coexist.
        if self.use_coauthor:
            cid, ccnt = build_coauthor(pairs, self.coauth, self.a2p, self.author_refdeg)
            cidt = torch.as_tensor(cid, dtype=torch.long, device=self.device)
            frac = (torch.as_tensor(ccnt, dtype=torch.float, device=self.device)
                    / self.refdeg_dev.new_tensor(self.n_coauthors)[a].clamp(min=1.0))
            d["chans"].append({"id": cidt.clamp(min=0), "mask": cidt >= 0, "frac": frac,
                               "feat": self.a_prof, "deg": self.refdeg_dev})
        if self.use_cociteauthor:
            cid, _, cmaxj = build_cociteauthor(pairs, self.a2p, self.p2a)
            cidt = torch.as_tensor(cid, dtype=torch.long, device=self.device)
            frac = torch.as_tensor(cmaxj, dtype=torch.float, device=self.device)  # max-jaccard strength
            d["chans"].append({"id": cidt.clamp(min=0), "mask": cidt >= 0, "frac": frac,
                               "feat": self.a_prof, "deg": self.refdeg_dev})
        if self.use_hypergraph:                              # paper co-reference hypergraph (paper-typed)
            cid, _, cstr = build_corefpaper(pairs, self.a2p, self.p2a)
            cidt = torch.as_tensor(cid, dtype=torch.long, device=self.device)
            frac = torch.as_tensor(cstr, dtype=torch.float, device=self.device)  # log1p max co-ref count
            d["chans"].append({"id": cidt.clamp(min=0), "mask": cidt >= 0, "frac": frac,
                               "feat": self.pf_dev, "deg": self.cite_deg_dev})
        if self.semknn > 0:                                  # semantic-kNN cold-start rescue (paper-typed)
            cid, ccnt = build_semknn(pairs, self.a2p, self.sem_nbr, self.cite_deg)
            cidt = torch.as_tensor(cid, dtype=torch.long, device=self.device)
            frac = torch.as_tensor(np.log1p(ccnt), dtype=torch.float, device=self.device)
            d["chans"].append({"id": cidt.clamp(min=0), "mask": cidt >= 0, "frac": frac,
                               "feat": self.pf_dev, "deg": self.cite_deg_dev})
        return d

    def gather(self, src, sl):
        ovf = self.pf_dev[src["idt"][sl]]
        deg = self.cite_deg_dev[src["idt"][sl]]
        ovd = torch.stack([1.0 / torch.log1p(deg.clamp(min=1.0) + 1.0), torch.log1p(deg)], dim=-1)
        args = [self.pf_dev[src["p"][sl]], self.a_prof[src["a"][sl]], ovf, ovd,
                src["mask"][sl], src["cnt"][sl], src["ra"][sl], src["sf"][sl]]
        extra = []                                            # per-channel feat/deg tables (author- or paper-typed)
        for ch in src["chans"]:
            cid = ch["id"][sl]
            crd = ch["deg"][cid]
            cdeg = torch.stack([1.0 / torch.log1p(crd.clamp(min=1.0) + 1.0), torch.log1p(crd)], dim=-1)
            extra.append((ch["feat"][cid], cdeg, ch["mask"][sl], ch["frac"][sl]))
        kw = {"extra": extra}
        if self.id_emb > 0:
            kw["a_idx"] = src["a"][sl]; kw["p_idx"] = src["p"][sl]
        return tuple(args), kw

    def make_train(self, sup_refs):
        anchor = np.repeat(sup_refs[:, 0], self.neg_ratio)
        neg = self.tr_sampler.sample_random(anchor)
        pairs = np.concatenate([sup_refs, neg])
        y = np.r_[np.ones(len(sup_refs)), np.zeros(len(neg))].astype(np.float32)
        return pairs, y


def _agg_scores(arrs, method):
    if method == "mean":
        return np.mean(arrs, axis=0)
    if method == "rank":
        def _rank(x):
            r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x))
            return r / max(len(x) - 1, 1)
        return np.mean([_rank(a) for a in arrs], axis=0)
    if method == "logit":
        z = [np.log(np.clip(a, 1e-6, 1 - 1e-6) / (1 - np.clip(a, 1e-6, 1 - 1e-6))) for a in arrs]
        return np.mean(z, axis=0)
    raise ValueError(method)


def _param_groups(model, wd, id_wd):
    emb, rest = [], []
    for name, prm in model.named_parameters():
        (emb if name.startswith(("author_emb", "paper_emb")) else rest).append(prm)
    if not emb:
        return [{"params": rest, "weight_decay": wd}]
    return [{"params": rest, "weight_decay": wd}, {"params": emb, "weight_decay": id_wd}]


def train_loop(h, model, src_tr, y_tr, epochs, lr, wd, batch, device, src_val=None, y_val=None,
               id_wd=None, ssl_weight=0.0, ssl_temp=0.2, ssl_drop=0.3, ssl_bs=4096, ssl_mode="dropout"):
    opt = torch.optim.Adam(_param_groups(model, wd, wd if id_wd is None else id_wd), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    yt = torch.tensor(y_tr, device=device); n = src_tr["n"]
    best = (-1.0, -1, 0.5)

    @torch.no_grad()
    def pred(src):
        model.eval(); out = np.zeros(src["n"])
        for i in range(0, src["n"], batch):
            sl = slice(i, min(i + batch, src["n"]))
            a_, kw_ = h.gather(src, sl)
            out[i:sl.stop] = torch.sigmoid(model(*a_, **kw_)).cpu().numpy()
        return out

    for ep in range(epochs):
        model.train(); perm = torch.randperm(n, device=device)
        for i in range(0, n, batch):
            bi = perm[i:i + batch]; opt.zero_grad()
            a_, kw_ = h.gather(src_tr, bi)
            if ssl_weight > 0 and ssl_mode == "meta":           # HGCL meta-network cross-view contrast
                logit, zm, zo, mvalid = model(*a_, **kw_, return_meta=True)
            elif ssl_weight > 0 and ssl_mode == "crossview":    # HeCo cross-view co-contrast
                logit = model(*a_, **kw_)
                _, f1 = model(*a_, **kw_, return_feat=True, view="schema")
                _, f2 = model(*a_, **kw_, return_feat=True, view="metapath")
            elif ssl_weight > 0:                                # SGL: two connector-dropout views
                logit, f1 = model(*a_, **kw_, return_feat=True, conn_drop=ssl_drop)
                _, f2 = model(*a_, **kw_, return_feat=True, conn_drop=ssl_drop)
            else:
                logit = model(*a_, **kw_)
            loss = F.binary_cross_entropy_with_logits(logit, yt[bi])
            if ssl_weight > 0 and ssl_mode == "meta":           # align meta-mapped aux with cite view
                vidx = mvalid.nonzero(as_tuple=True)[0]
                if vidx.numel() > 1:
                    m = min(ssl_bs, vidx.numel())
                    pick = vidx[torch.randperm(vidx.numel(), device=device)[:m]]
                    sim = (zm[pick] @ zo[pick].t()) / ssl_temp
                    tgt = torch.arange(m, device=device)
                    ssl = 0.5 * (F.cross_entropy(sim, tgt) + F.cross_entropy(sim.t(), tgt))
                    loss = loss + ssl_weight * ssl
            elif ssl_weight > 0:                                # InfoNCE on a capped sub-batch
                m = min(ssl_bs, f1.shape[0])
                idx = torch.randperm(f1.shape[0], device=device)[:m]
                z1 = F.normalize(model.ssl_proj(f1[idx]), dim=-1)
                z2 = F.normalize(model.ssl_proj(f2[idx]), dim=-1)
                sim = (z1 @ z2.t()) / ssl_temp
                tgt = torch.arange(m, device=device)
                ssl = 0.5 * (F.cross_entropy(sim, tgt) + F.cross_entropy(sim.t(), tgt))
                loss = loss + ssl_weight * ssl
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        if src_val is not None:
            vs = pred(src_val); res = _best_macro_f1_threshold(y_val, vs)
            m = macro(y_val, vs, res.threshold)
            frac = float((vs >= res.threshold).mean())
            if m > best[0]:
                best = (m, ep, frac)
    return best, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--neg-ratio", type=int, default=2)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--ens-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--coauthor", action="store_true",
                    help="add the A-coauthor-A-cite-P instance channel (v14)")
    ap.add_argument("--select-splits", type=int, default=1,
                    help="number of per-author Phase-A splits; epoch/pos-rate are the medians")
    ap.add_argument("--ens-agg", choices=["mean", "rank", "logit"], default="mean",
                    help="how to aggregate the seed ensemble before thresholding")
    ap.add_argument("--heads", type=int, default=1, help="attention heads over connectors (v15)")
    ap.add_argument("--learn-temp", action="store_true", help="learned attention temperature (v15)")
    ap.add_argument("--rel-fusion", action="store_true",
                    help="R-HGNN-style cross-relation fusion of the citation/coauthor channels (v18)")
    ap.add_argument("--cociteauthor", action="store_true",
                    help="add the co-citing-author (user-based CF) instance channel (v19)")
    ap.add_argument("--hypergraph", action="store_true",
                    help="add the paper co-reference HYPERGRAPH instance channel (group co-occurrence)")
    ap.add_argument("--semknn", type=int, default=0,
                    help="add the semantic-kNN cold-start rescue channel (top-N USE-embedding neighbors). 0=off")
    ap.add_argument("--semknn-cold-deg", type=int, default=0,
                    help="restrict semantic neighbors to papers with citation-degree <= this (0=all papers)")
    ap.add_argument("--no-struct", action="store_true",
                    help="disable the 3 struct-scalar decoder features (n_struct=0); the hypergraph "
                         "channel only helped held-out without the struct scalars")
    ap.add_argument("--hettree", action="store_true",
                    help="HetTree-style 2-level semantic-tree channel fusion (cite vs social group)")
    ap.add_argument("--id-emb", type=int, default=0,
                    help="collaborative-filtering author ID embedding dim (0=off) (v16)")
    ap.add_argument("--paper-id", action="store_true", help="also embed papers (rejected; cold-start)")
    ap.add_argument("--id-wd", type=float, default=None, help="weight decay for ID embeddings")
    ap.add_argument("--ssl-weight", type=float, default=0.0,
                    help="SGL-style auxiliary InfoNCE weight: contrast two connector-dropout views "
                         "(sharp-preserving regularizer; arXiv:2010.10783). 0 = off (v20 uses 0.5)")
    ap.add_argument("--ssl-temp", type=float, default=0.2, help="InfoNCE temperature for --ssl-weight")
    ap.add_argument("--ssl-drop", type=float, default=0.3,
                    help="connector dropout rate used to build the two contrastive views")
    ap.add_argument("--ssl-bs", type=int, default=4096,
                    help="sub-batch size for the O(n^2) InfoNCE similarity matrix")
    ap.add_argument("--ssl-mode", choices=["dropout", "crossview", "meta"], default="dropout",
                    help="auxiliary SSL objective: dropout (SGL, v20), crossview (HeCo), meta (HGCL)")
    ap.add_argument("--save-seed-scores", type=str, default=None,
                    help="npz path to dump per-seed TEST scores + bfrac/estar (for cross-config pooling)")
    ap.add_argument("--neg-seed", type=int, default=None,
                    help="separate RNG seed for the TRAINING negatives (bagging member for the "
                         "diverse pool); val negatives keep the default stream")
    ap.add_argument("--name", type=str, default="v13_cnsgnn")
    ap.add_argument("--n2v-emb", type=str, default=None,
                    help="path to [num_papers,D] node2vec .npy to concat onto paper_feature (L2-norm)")
    args = ap.parse_args()

    cfg = config.Config(seed=0); config.set_seed(0)
    device = cfg.resolved_device(); print(f"device={device}", flush=True)
    raw = load_raw()
    if args.n2v_emb:
        import dataclasses as _dc2
        emb = np.load(args.n2v_emb).astype(np.float32)
        assert emb.shape[0] == raw.num_papers, f"n2v rows {emb.shape[0]} != num_papers {raw.num_papers}"
        et = torch.nn.functional.normalize(torch.as_tensor(emb), dim=1)
        raw = _dc2.replace(raw, paper_feature=torch.cat([raw.paper_feature, et], dim=1))
        print(f"n2v-emb fused: paper_feature -> {tuple(raw.paper_feature.shape)} (feat_dim={raw.feat_dim})", flush=True)
    test_pairs = raw.test_refs
    n_extra = int(args.coauthor) + int(args.cociteauthor) + int(args.hypergraph) + int(args.semknn > 0)  # extra channels
    n_struct = 0 if args.no_struct else len(FEATS)

    # ---- Phase A: select epoch + positive-rate, median over N per-author 90/10 holdouts ----
    epochs_sel, fracs_sel, mf1s = [], [], []
    for s in range(args.select_splits):
        sup, val = per_author_split(raw.train_refs, frac_val=0.1, seed=s)
        hA = Harness(raw, sup, device, args.neg_ratio, cfg.seed + s, use_coauthor=args.coauthor,
                     use_cociteauthor=args.cociteauthor, id_emb=args.id_emb, neg_seed=args.neg_seed,
                     use_hypergraph=args.hypergraph, semknn=args.semknn, semknn_cold_deg=args.semknn_cold_deg)
        tr_pairs, tr_y = hA.make_train(sup); hA.fit_norm(tr_pairs)
        val_neg = hA.sampler.sample_random(val[:, 0])
        val_pairs = np.concatenate([val, val_neg]); val_y = np.r_[np.ones(len(val)), np.zeros(len(val_neg))]
        srcA, yA = hA.pack(tr_pairs), tr_y
        srcV = hA.pack(val_pairs)
        config.set_seed(s)
        modelA = CNSGNN(raw.feat_dim, args.hidden, args.dropout, n_struct=n_struct,
                        use_coauthor=args.coauthor, n_extra=n_extra, heads=args.heads,
                        learn_temp=args.learn_temp, rel_fusion=args.rel_fusion,
                        id_emb=args.id_emb, num_authors=raw.num_authors, num_papers=raw.num_papers,
                        paper_id=args.paper_id, meta_ssl=(args.ssl_mode == "meta"),
                        hettree=args.hettree).to(device)
        (bm, be, bfrac), _ = train_loop(hA, modelA, srcA, yA, args.max_epochs, args.lr, args.wd,
                                        args.batch, device, srcV, val_y, id_wd=args.id_wd,
                                        ssl_weight=args.ssl_weight, ssl_temp=args.ssl_temp,
                                        ssl_drop=args.ssl_drop, ssl_bs=args.ssl_bs, ssl_mode=args.ssl_mode)
        epochs_sel.append(be + 1); fracs_sel.append(bfrac); mf1s.append(bm)
        print(f"Phase A split {s}: val_mF1={bm:.4f} @ epoch={be} (train {be+1}) pos_rate={bfrac:.4f}", flush=True)
    Estar = int(np.median(epochs_sel)); bfrac = float(np.median(fracs_sel))
    print(f"Phase A selected (median of {args.select_splits}): train_epochs={Estar} pos_rate={bfrac:.4f} "
          f"(val_mF1 mean={np.mean(mf1s):.4f})", flush=True)

    # ---- Phase B: refit on ALL refs for Estar epochs, predict test, threshold to bfrac ----
    hB = Harness(raw, raw.train_refs, device, args.neg_ratio, cfg.seed, use_coauthor=args.coauthor,
                 use_cociteauthor=args.cociteauthor, id_emb=args.id_emb, neg_seed=args.neg_seed,
                 use_hypergraph=args.hypergraph, semknn=args.semknn, semknn_cold_deg=args.semknn_cold_deg)
    tr_pairs_b, tr_y_b = hB.make_train(raw.train_refs); hB.fit_norm(tr_pairs_b)
    srcB, yB = hB.pack(tr_pairs_b), tr_y_b
    srcT = hB.pack(test_pairs)
    seed_scores = []
    for sd in args.ens_seeds:
        config.set_seed(sd)
        model = CNSGNN(raw.feat_dim, args.hidden, args.dropout, n_struct=n_struct,
                       use_coauthor=args.coauthor, n_extra=n_extra, heads=args.heads,
                       learn_temp=args.learn_temp, rel_fusion=args.rel_fusion,
                       id_emb=args.id_emb, num_authors=raw.num_authors, num_papers=raw.num_papers,
                       paper_id=args.paper_id, meta_ssl=(args.ssl_mode == "meta"),
                       hettree=args.hettree).to(device)
        _, pred = train_loop(hB, model, srcB, yB, Estar, args.lr, args.wd, args.batch, device,
                             id_wd=args.id_wd, ssl_weight=args.ssl_weight, ssl_temp=args.ssl_temp,
                             ssl_drop=args.ssl_drop, ssl_bs=args.ssl_bs, ssl_mode=args.ssl_mode)
        seed_scores.append(pred(srcT))
        print(f"  seed {sd} done", flush=True)
    if args.save_seed_scores:
        np.savez(args.save_seed_scores, seed_scores=np.stack(seed_scores),
                 bfrac=np.float64(bfrac), estar=np.int64(Estar))
        print(f"saved {len(seed_scores)} seed test-scores -> {args.save_seed_scores}", flush=True)
    ens = _agg_scores(seed_scores, args.ens_agg)

    thr = threshold_for_pos_rate(ens, bfrac)
    pred_bin = (ens >= thr).astype(np.int64)
    save_scores(args.name, ens)
    path = write_submission(pred_bin, name=args.name)
    print(f"\nfrac_pred_pos={pred_bin.mean():.4f} (target {bfrac:.4f})  thr={thr:.4f}", flush=True)
    print(f"submission -> {path}", flush=True)


if __name__ == "__main__":
    main()
