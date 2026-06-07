"""Size the SEAL enclosing subgraphs before building the model.

For predicting (author a -> paper p), the 1-hop enclosing subgraph in PAPER space is:
  P_a = papers a references (train)   ;   N_p = citation neighbors of p (+ p itself)
subgraph paper nodes = P_a  U  N_p ; the OVERLAP P_a & N_p is the common-neighbor signal
(exactly what jaccard/metapath_ra encode). We measure |P_a|, |N_p|, union, overlap over
sampled positive AND random-negative pairs to decide if per-pair subgraph GNN is tractable.
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_raw  # noqa: E402
from src.splits import NegativeSampler  # noqa: E402
from collections import defaultdict


def main():
    raw = load_raw()
    refs = raw.train_refs
    cite = raw.citation
    # author -> set(papers)
    a2p = defaultdict(set)
    for a, p in refs:
        a2p[int(a)].add(int(p))
    # paper -> citation neighbors (undirected)
    p2p = defaultdict(set)
    for u, v in cite:
        p2p[int(u)].add(int(v)); p2p[int(v)].add(int(u))
    rc = np.array([len(s) for s in a2p.values()])
    cd = np.array([len(s) for s in p2p.values()])
    print(f"authors with refs={len(rc)}  refs/author: mean={rc.mean():.1f} median={np.median(rc):.0f} "
          f"p90={np.percentile(rc,90):.0f} p99={np.percentile(rc,99):.0f} max={rc.max()}")
    print(f"papers with cites={len(cd)}  cite-deg: mean={cd.mean():.1f} median={np.median(cd):.0f} "
          f"p90={np.percentile(cd,90):.0f} p99={np.percentile(cd,99):.0f} max={cd.max()}")

    rng = np.random.default_rng(0)
    idx = rng.choice(len(refs), size=20000, replace=False)
    pos = refs[idx]
    sampler = NegativeSampler(raw, raw.train_refs, seed=0)
    neg = sampler.sample_random(pos[:, 0])
    ov_by = {}
    for name, pairs, is_pos in [("POS", pos, True), ("NEG", neg, False)]:
        ov = []
        for a, p in pairs:
            a, p = int(a), int(p)
            Pa = a2p.get(a, set())
            if is_pos:
                Pa = Pa - {p}          # SEAL: remove the target edge (no leak)
            Np = p2p.get(p, set())     # citation neighbors of p, EXCLUDING p itself
            ov.append(len(Pa & Np))
        ov = np.array(ov); ov_by[name] = ov
        print(f"\n[{name}] leak-free overlap-set size: mean={ov.mean():.2f} median={np.median(ov):.0f} "
              f"p90={np.percentile(ov,90):.0f} p99={np.percentile(ov,99):.0f} max={ov.max()} "
              f"frac_zero={np.mean(ov==0):.3f}")

    # headroom: among pairs WITH overlap>=k, what is the pos:neg mix? (where content can help)
    print("\n--- mixed-label region (where a content-aware GNN could beat the count heuristic) ---")
    for k in [1, 2, 3, 5]:
        np_pos = int(np.sum(ov_by["POS"] >= k)); np_neg = int(np.sum(ov_by["NEG"] >= k))
        tot = np_pos + np_neg
        print(f"overlap>={k}: pos={np_pos} neg={np_neg}  "
              f"neg_rate_among_overlap={ (np_neg/tot if tot else 0):.4f}")
    # invisible positives (heuristic's false negatives): overlap==0 but positive
    print(f"\ninvisible positives (overlap==0): {int(np.sum(ov_by['POS']==0))}/{len(ov_by['POS'])} "
          f"= {np.mean(ov_by['POS']==0):.4f}  -> heuristic floors these to ~0")
    print(f"spurious-overlap negatives (overlap>=1): {int(np.sum(ov_by['NEG']>=1))}/{len(ov_by['NEG'])} "
          f"= {np.mean(ov_by['NEG']>=1):.4f}  -> heuristic lifts these above 0")


if __name__ == "__main__":
    main()
