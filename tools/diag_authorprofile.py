"""Feasibility check for an AUTHOR-PROFILE semantic signal (a genuinely different axis from paper-kNN).

semantic-kNN (v25) asks: is paper p near a *specific* paper the author cited? That axis is extracted
and weight-saturated. This asks a different question: is paper p topically aligned with the author's
*entire body of work*? We represent author a by the mean USE embedding of their reference papers
(a's semantic centroid) and measure cos(p, centroid). If disconnected positives score much higher
than disconnected negatives, the centroid-fit is a new discriminative axis worth building as a channel.

Reports separation for BOTH disconnected pairs (cold-start) and connected pairs (does it add signal
on top of the structural channels the model already has?).
"""
from __future__ import annotations
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import defaultdict
from src import config  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from tools.eval_cnsgnn import build_overlap, build_coauthor, build_cociteauthor  # noqa: E402
from tools.eval_fusion_holdout import three_way_split  # noqa: E402


def main():
    cfg = config.Config(seed=0); config.set_seed(0)
    raw = load_raw()
    train_pos, sel_pos, tst_pos = three_way_split(raw, seed=0)
    sampler = NegativeSampler(raw, raw.train_refs, seed=cfg.seed)
    sampler.sample_random(sel_pos[:, 0])
    tst_neg = sampler.sample_random(tst_pos[:, 0])
    tst_pairs = np.concatenate([tst_pos, tst_neg])
    tst_y = np.r_[np.ones(len(tst_pos)), np.zeros(len(tst_neg))]

    a2p = defaultdict(set)
    for a, p in train_pos:
        a2p[int(a)].add(int(p))
    a2p = dict(a2p)
    a2p_arr = {k: np.array(sorted(v)) for k, v in a2p.items()}
    p2a = defaultdict(list)
    for a, ps in a2p.items():
        for p in ps:
            p2a[int(p)].append(a)
    p2a = dict(p2a)
    p2p = defaultdict(list)
    for u, v in raw.citation:
        p2p[int(u)].append(int(v)); p2p[int(v)].append(int(u))
    p2p = {k: np.array(sorted(set(v))) for k, v in p2p.items()}
    cite_deg = np.ones(raw.num_papers)
    for k, v in p2p.items():
        cite_deg[k] = len(v)
    coauth = defaultdict(set)
    for u, v in raw.coauthor:
        coauth[int(u)].add(int(v)); coauth[int(v)].add(int(u))
    coauth = {k: np.array(sorted(v)) for k, v in coauth.items()}
    refdeg = np.ones(raw.num_authors)
    for a, ps in a2p.items():
        refdeg[a] = len(ps)

    _, ov = build_overlap(tst_pairs, a2p, p2p, cite_deg)
    _, co = build_coauthor(tst_pairs, coauth, a2p, refdeg)
    _, cca, _ = build_cociteauthor(tst_pairs, a2p, p2a)
    connected = (ov + co + cca) > 0

    dev = cfg.resolved_device()
    F = torch.nn.functional.normalize(raw.paper_feature.to(dev), dim=1)

    # author centroid = normalized mean of reference-paper embeddings
    sims = np.full(len(tst_pairs), np.nan, dtype=np.float64)
    BS = 4096
    for s in range(0, len(tst_pairs), BS):
        chunk = tst_pairs[s:s + BS]
        for i, (a, p) in enumerate(chunk):
            refs = a2p_arr.get(int(a))
            if refs is None or len(refs) == 0:
                continue
            cen = F[torch.as_tensor(refs, device=dev)].mean(0)
            cen = torch.nn.functional.normalize(cen, dim=0)
            sims[s + i] = float(torch.dot(cen, F[int(p)]).item())

    valid = ~np.isnan(sims)
    def stat(mask):
        m = mask & valid
        return sims[m].mean(), sims[m].std(), int(m.sum())

    for label, conmask in (("DISCONNECTED", ~connected), ("CONNECTED", connected)):
        pm, ps, pn = stat(conmask & (tst_y == 1))
        nm, ns, nn = stat(conmask & (tst_y == 0))
        gap = pm - nm
        print(f"{label}: pos centroid-sim mean={pm:.4f}±{ps:.3f} (n={pn})  "
              f"neg mean={nm:.4f}±{ns:.3f} (n={nn})  gap={gap:+.4f}", flush=True)

    # simple AUC of centroid-sim as a standalone classifier on disconnected pairs
    from sklearn.metrics import roc_auc_score
    for label, conmask in (("DISCONNECTED", ~connected), ("CONNECTED", connected)):
        m = conmask & valid
        if m.sum() > 10 and len(np.unique(tst_y[m])) == 2:
            auc = roc_auc_score(tst_y[m], sims[m])
            print(f"{label}: centroid-sim standalone AUC={auc:.4f} (coverage={m.mean():.3f})", flush=True)


if __name__ == "__main__":
    main()
