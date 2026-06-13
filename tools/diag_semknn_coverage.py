"""Feasibility check for semantic-kNN structure completion (cold-start rescue).

For the held-out test positives that are currently DISCONNECTED (no citation-overlap,
coauthor, or cociteauthor connector), ask: do paper p's top-k USE-embedding neighbors land
in author a's reference set a2p[a]? If yes, a semantic-kNN edge would create a connector and
let the GNN rescue the pair. Reports rescue coverage; if high, the channel is worth building.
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
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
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
    p2a = defaultdict(list)
    for a, ps in a2p.items():
        for p in ps:
            p2a[p].append(a)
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
    disc = (ov + co + cca) == 0
    disc_pos = disc & (tst_y == 1)
    print(f"held-out test pairs={len(tst_y)} disconnected={disc.mean():.3f} "
          f"disconnected_positives={int(disc_pos.sum())}", flush=True)

    # build semantic kNN on GPU (cosine top-K), chunked
    dev = cfg.resolved_device()
    F = torch.nn.functional.normalize(raw.paper_feature.to(dev), dim=1)
    pairs_dp = tst_pairs[disc_pos]
    # for each disconnected-positive's paper p, get top-K neighbors and test membership in a2p[a]
    rescued = 0; rescued_2 = 0
    BS = 2048
    # precompute author ref-sets as arrays once
    for s in range(0, len(pairs_dp), BS):
        chunk = pairs_dp[s:s + BS]
        ps = torch.as_tensor(chunk[:, 1], dtype=torch.long, device=dev)
        sims = F[ps] @ F.t()                                   # (b, num_papers)
        sims.scatter_(1, ps.view(-1, 1), -2.0)                 # exclude self
        topk = sims.topk(K, dim=1).indices.cpu().numpy()       # (b, K)
        for i, (a, p) in enumerate(chunk):
            refs = a2p.get(int(a), set())
            hit = sum(1 for q in topk[i] if int(q) in refs)
            if hit >= 1:
                rescued += 1
            if hit >= 2:
                rescued_2 += 1
    n = len(pairs_dp)
    print(f"semantic-kNN K={K}: disconnected-positives with >=1 sem-neighbor in author refs = "
          f"{rescued}/{n} ({rescued/max(n,1):.1%}); with >=2 = {rescued_2}/{n} ({rescued_2/max(n,1):.1%})",
          flush=True)

    # control: same check on disconnected NEGATIVES (should be much lower if signal is real)
    disc_neg = disc & (tst_y == 0)
    pairs_dn = tst_pairs[disc_neg]
    idx = np.random.default_rng(0).choice(len(pairs_dn), size=min(len(pairs_dn), len(pairs_dp)), replace=False)
    pairs_dn = pairs_dn[idx]
    rn = 0
    for s in range(0, len(pairs_dn), BS):
        chunk = pairs_dn[s:s + BS]
        ps = torch.as_tensor(chunk[:, 1], dtype=torch.long, device=dev)
        sims = F[ps] @ F.t(); sims.scatter_(1, ps.view(-1, 1), -2.0)
        topk = sims.topk(K, dim=1).indices.cpu().numpy()
        for i, (a, p) in enumerate(chunk):
            refs = a2p.get(int(a), set())
            if any(int(q) in refs for q in topk[i]):
                rn += 1
    print(f"CONTROL disconnected-NEGATIVES with >=1 sem-neighbor in refs = {rn}/{len(pairs_dn)} "
          f"({rn/max(len(pairs_dn),1):.1%})", flush=True)


if __name__ == "__main__":
    main()
