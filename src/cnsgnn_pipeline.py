"""CNS-GNN training and submission pipeline (two-phase select + fit-all)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .baselines import BASELINES
from .data import load_raw
from .logging_utils import log_experiment
from .metrics import _best_macro_f1_threshold, threshold_for_pos_rate
from .models import cnsgnn as _cnsgnn

CNSGNN = _cnsgnn.CNSGNN
build_coauthor = _cnsgnn.build_coauthor
build_overlap = _cnsgnn.build_overlap
from .predict import save_scores, write_submission
from .splits import NegativeSampler

# Structural scalars fed to the CNS-GNN decoder (matches the v10 blend features).
STRUCT_FEATS = ["jaccard", "metapath_ra", "metapath_cocite"]


def per_author_split(refs, frac_val, seed):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for i, (a, _) in enumerate(refs):
        by[int(a)].append(i)
    sup, val = [], []
    for a, idxs in by.items():
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        k = max(1, int(round(len(idxs) * frac_val))) if len(idxs) > 1 else 0
        val.extend(idxs[:k].tolist())
        sup.extend(idxs[k:].tolist())
    return refs[np.array(sup)], refs[np.array(val)]


def cnsgnn_param_groups(model, wd, id_wd):
    emb, rest = [], []
    for name, prm in model.named_parameters():
        (emb if name.startswith(("author_emb", "paper_emb")) else rest).append(prm)
    if not emb:
        return [{"params": rest, "weight_decay": wd}]
    return [{"params": rest, "weight_decay": wd}, {"params": emb, "weight_decay": id_wd}]


def agg_scores(arrs, method):
    if method == "mean":
        return np.mean(arrs, axis=0)
    if method == "rank":
        def _rank(x):
            r = np.empty(len(x))
            r[np.argsort(x)] = np.arange(len(x))
            return r / max(len(x) - 1, 1)
        return np.mean([_rank(a) for a in arrs], axis=0)
    if method == "logit":
        z = [
            np.log(np.clip(a, 1e-6, 1 - 1e-6) / (1 - np.clip(a, 1e-6, 1 - 1e-6)))
            for a in arrs
        ]
        return np.mean(z, axis=0)
    raise ValueError(method)


class CNSHarness:
    """Precomputed graph + feature pipeline for one set of support refs."""

    def __init__(self, raw, sup_refs, device, neg_ratio, seed, use_coauthor=False, id_emb=0):
        self.raw = raw
        self.device = device
        self.neg_ratio = neg_ratio
        self.use_coauthor = use_coauthor
        self.id_emb = id_emb
        self.sampler = NegativeSampler(raw, raw.train_refs, seed=seed)
        a2p = defaultdict(set)
        for a, p in sup_refs:
            a2p[int(a)].add(int(p))
        self.a2p = {k: v for k, v in a2p.items()}
        p2p = defaultdict(list)
        for u, v in raw.citation:
            p2p[int(u)].append(int(v))
            p2p[int(v)].append(int(u))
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
        self.fitted = {n: BASELINES[n]().fit(raw, sup_refs) for n in STRUCT_FEATS}
        self.lo = self.hi = self.rng = None
        coauth = defaultdict(set)
        for u, v in raw.coauthor:
            coauth[int(u)].add(int(v))
            coauth[int(v)].add(int(u))
        self.coauth = {k: np.array(sorted(v)) for k, v in coauth.items()}
        self.author_refdeg = np.ones(raw.num_authors, dtype=np.float64)
        for a, ps in self.a2p.items():
            self.author_refdeg[a] = len(ps)
        self.n_coauthors = np.ones(raw.num_authors, dtype=np.float64)
        for a, cs in self.coauth.items():
            self.n_coauthors[a] = len(cs)
        self.refdeg_dev = torch.tensor(self.author_refdeg, dtype=torch.float, device=device)

    def fmat(self, pairs):
        return np.stack(
            [np.asarray(self.fitted[n].score(pairs), dtype=np.float64) for n in STRUCT_FEATS],
            axis=1,
        )

    def fit_norm(self, train_pairs):
        m = self.fmat(train_pairs)
        self.lo = m.min(0)
        self.hi = m.max(0)
        self.rng = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)

    def nrm(self, pairs):
        return np.clip((self.fmat(pairs) - self.lo) / self.rng, 0, 1)

    def pack(self, pairs):
        ids, cnt = build_overlap(pairs, self.a2p, self.p2p, self.cite_deg)
        a = torch.as_tensor(pairs[:, 0], dtype=torch.long, device=self.device)
        p = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=self.device)
        idt = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        mask = idt >= 0
        idt = idt.clamp(min=0)
        cntt = torch.as_tensor(cnt, dtype=torch.float, device=self.device)
        deg = self.cite_deg_dev[idt]
        ra = ((1.0 / torch.log1p(deg.clamp(min=1.0) + 1.0)) * mask).sum(1)
        sf = torch.tensor(self.nrm(pairs), dtype=torch.float, device=self.device)
        d = dict(a=a, p=p, idt=idt, mask=mask, cnt=cntt, ra=ra, sf=sf, n=len(pairs))
        if self.use_coauthor:
            cid, ccnt = build_coauthor(pairs, self.coauth, self.a2p, self.author_refdeg)
            cidt = torch.as_tensor(cid, dtype=torch.long, device=self.device)
            d["cmask"] = cidt >= 0
            d["cid"] = cidt.clamp(min=0)
            d["cfrac"] = (
                torch.as_tensor(ccnt, dtype=torch.float, device=self.device)
                / self.refdeg_dev.new_tensor(self.n_coauthors)[a].clamp(min=1.0)
            )
        return d

    def gather(self, src, sl):
        ovf = self.pf_dev[src["idt"][sl]]
        deg = self.cite_deg_dev[src["idt"][sl]]
        ovd = torch.stack(
            [1.0 / torch.log1p(deg.clamp(min=1.0) + 1.0), torch.log1p(deg)], dim=-1
        )
        args = [
            self.pf_dev[src["p"][sl]], self.a_prof[src["a"][sl]], ovf, ovd,
            src["mask"][sl], src["cnt"][sl], src["ra"][sl], src["sf"][sl],
        ]
        if self.use_coauthor:
            cid = src["cid"][sl]
            crd = self.refdeg_dev[cid]
            co_deg = torch.stack(
                [1.0 / torch.log1p(crd.clamp(min=1.0) + 1.0), torch.log1p(crd)], dim=-1
            )
            args += [self.a_prof[cid], co_deg, src["cmask"][sl], src["cfrac"][sl]]
        kw = {}
        if self.id_emb > 0:
            kw["a_idx"] = src["a"][sl]
            kw["p_idx"] = src["p"][sl]
        return tuple(args), kw

    def make_train(self, sup_refs):
        anchor = np.repeat(sup_refs[:, 0], self.neg_ratio)
        neg = self.sampler.sample_random(anchor)
        pairs = np.concatenate([sup_refs, neg])
        y = np.r_[np.ones(len(sup_refs)), np.zeros(len(neg))].astype(np.float32)
        return pairs, y


def _train_loop(h, model, src_tr, y_tr, epochs, lr, wd, batch, device, src_val=None, y_val=None,
                id_wd=None):
    opt = torch.optim.Adam(
        cnsgnn_param_groups(model, wd, wd if id_wd is None else id_wd), lr=lr
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    yt = torch.tensor(y_tr, device=device)
    n = src_tr["n"]
    best = (-1.0, -1, 0.5)

    @torch.no_grad()
    def pred(src):
        model.eval()
        out = np.zeros(src["n"])
        for i in range(0, src["n"], batch):
            sl = slice(i, min(i + batch, src["n"]))
            a_, kw_ = h.gather(src, sl)
            out[i:sl.stop] = torch.sigmoid(model(*a_, **kw_)).cpu().numpy()
        return out

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch):
            bi = perm[i:i + batch]
            opt.zero_grad()
            a_, kw_ = h.gather(src_tr, bi)
            loss = F.binary_cross_entropy_with_logits(model(*a_, **kw_), yt[bi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if src_val is not None:
            vs = pred(src_val)
            res = _best_macro_f1_threshold(y_val, vs)
            m = thresholded_macro_f1(y_val, vs, res.threshold)
            frac = float((vs >= res.threshold).mean())
            if m > best[0]:
                best = (m, ep, frac)
    return best, pred


def thresholded_macro_f1(y, scores, thr):
    from .metrics import thresholded_metrics
    return thresholded_metrics(y, scores, threshold=thr)["macro_f1"]


def train_cnsgnn(args) -> None:
    """Two-phase CNS-GNN training: select epoch/rate on holdout, refit on full train."""
    cfg = config.Config(seed=args.seed, device=args.device)
    config.ensure_dirs()
    config.set_seed(cfg.seed)
    device = cfg.resolved_device()
    print(f"device={device}", flush=True)

    raw = load_raw()
    test_pairs = raw.test_refs

    lr = getattr(args, "lr", 2e-3)
    wd = getattr(args, "wd", 1e-5)
    hidden = getattr(args, "hidden", 128)
    dropout = getattr(args, "dropout", 0.3)
    batch = getattr(args, "batch", 16384)
    neg_ratio = getattr(args, "neg_ratio", 2)
    max_epochs = getattr(args, "max_epochs", 40)
    ens_seeds = getattr(args, "ens_seeds", [0])
    use_coauthor = getattr(args, "coauthor", False)
    select_splits = getattr(args, "select_splits", 1)
    ens_agg = getattr(args, "ens_agg", "mean")
    heads = getattr(args, "heads", 1)
    learn_temp = getattr(args, "learn_temp", False)
    id_emb = getattr(args, "id_emb", 0)
    paper_id = getattr(args, "paper_id", False)
    id_wd = getattr(args, "id_wd", None)
    name = getattr(args, "name", "cnsgnn")

    # Phase A: select epoch + positive-rate (median over per-author holdouts).
    epochs_sel, fracs_sel, mf1s = [], [], []
    for s in range(select_splits):
        sup, val = per_author_split(raw.train_refs, frac_val=0.1, seed=s)
        hA = CNSHarness(
            raw, sup, device, neg_ratio, cfg.seed + s,
            use_coauthor=use_coauthor, id_emb=id_emb,
        )
        tr_pairs, tr_y = hA.make_train(sup)
        hA.fit_norm(tr_pairs)
        val_neg = hA.sampler.sample_random(val[:, 0])
        val_pairs = np.concatenate([val, val_neg])
        val_y = np.r_[np.ones(len(val)), np.zeros(len(val_neg))]
        srcA = hA.pack(tr_pairs)
        srcV = hA.pack(val_pairs)
        config.set_seed(s)
        modelA = CNSGNN(
            raw.feat_dim, hidden, dropout, n_struct=len(STRUCT_FEATS),
            use_coauthor=use_coauthor, heads=heads, learn_temp=learn_temp,
            id_emb=id_emb, num_authors=raw.num_authors, num_papers=raw.num_papers,
            paper_id=paper_id,
        ).to(device)
        (bm, be, bfrac), _ = _train_loop(
            hA, modelA, srcA, tr_y, max_epochs, lr, wd, batch, device,
            srcV, val_y, id_wd=id_wd,
        )
        epochs_sel.append(be + 1)
        fracs_sel.append(bfrac)
        mf1s.append(bm)
        print(
            f"Phase A split {s}: val_mF1={bm:.4f} @ epoch={be} "
            f"(train {be + 1}) pos_rate={bfrac:.4f}",
            flush=True,
        )
    estar = int(np.median(epochs_sel))
    bfrac = float(np.median(fracs_sel))
    print(
        f"Phase A selected (median of {select_splits}): train_epochs={estar} "
        f"pos_rate={bfrac:.4f} (val_mF1 mean={np.mean(mf1s):.4f})",
        flush=True,
    )

    # Phase B: refit on ALL refs, predict test, threshold to Phase-A positive rate.
    hB = CNSHarness(
        raw, raw.train_refs, device, neg_ratio, cfg.seed,
        use_coauthor=use_coauthor, id_emb=id_emb,
    )
    tr_pairs_b, tr_y_b = hB.make_train(raw.train_refs)
    hB.fit_norm(tr_pairs_b)
    srcB = hB.pack(tr_pairs_b)
    srcT = hB.pack(test_pairs)
    seed_scores = []
    for sd in ens_seeds:
        config.set_seed(sd)
        model = CNSGNN(
            raw.feat_dim, hidden, dropout, n_struct=len(STRUCT_FEATS),
            use_coauthor=use_coauthor, heads=heads, learn_temp=learn_temp,
            id_emb=id_emb, num_authors=raw.num_authors, num_papers=raw.num_papers,
            paper_id=paper_id,
        ).to(device)
        _, pred = _train_loop(
            hB, model, srcB, tr_y_b, estar, lr, wd, batch, device, id_wd=id_wd,
        )
        seed_scores.append(pred(srcT))
        print(f"  seed {sd} done", flush=True)
    ens = agg_scores(seed_scores, ens_agg)

    thr = threshold_for_pos_rate(ens, bfrac)
    pred_bin = (ens >= thr).astype(np.int64)
    save_scores(name, ens)
    path = write_submission(pred_bin, name=name)
    print(f"\nfrac_pred_pos={pred_bin.mean():.4f} (target {bfrac:.4f})  thr={thr:.4f}", flush=True)
    print(f"submission -> {path}", flush=True)

    co_tag = "+coauthor" if use_coauthor else ""
    log_experiment({
        "model": "cnsgnn",
        "config": (
            f"h{hidden}_e{estar}_nr{neg_ratio}_seeds{len(ens_seeds)}"
            f"{co_tag}_agg{ens_agg}"
        ),
        "val_f1": float(np.mean(mf1s)),
        "val_roc_auc": "",
        "val_pr_auc": "",
        "threshold": thr,
        "frac_pred_pos": float(pred_bin.mean()),
        "notes": f"phaseA_splits={select_splits}",
    })
