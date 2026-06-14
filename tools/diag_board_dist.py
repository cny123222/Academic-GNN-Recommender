#!/usr/bin/env python
"""Compare the BOARD test pairs vs our held-out source (train edges) on the axes that
the model relies on: author degree, paper in-degree, and connectivity (does the pair
have any graph evidence). If the board is systematically more cold-start/low-degree than
our held-out, then held-out selection is optimizing the WRONG distribution -> non-transfer."""
import numpy as np
from collections import defaultdict

def load_edges(path):
    a, p = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            x, y = line.split()[:2]
            a.append(int(x)); p.append(int(y))
    return np.array(a), np.array(p)

ta, tp = load_edges("data/bipartite_train_ann.txt")
ea, ep = load_edges("data/bipartite_test_ann.txt")
# citation graph (paper->paper)
ca, cb = load_edges("data/paper_file_ann.txt")

# author degree (# cited papers in train), paper popularity (# authors citing it in train)
auth_deg = defaultdict(int); pap_pop = defaultdict(int)
a2p = defaultdict(set)
for a, p in zip(ta, tp):
    auth_deg[a] += 1; pap_pop[p] += 1; a2p[a].add(p)

# paper citation neighbors (undirected) for connectivity check
pnb = defaultdict(set)
for x, y in zip(ca, cb):
    pnb[x].add(y); pnb[y].add(x)

def connected(a, p):
    # does author a cite any paper that is a citation-neighbor of p (1-hop bridge)?
    refs = a2p.get(a)
    if not refs:
        return False
    nb = pnb.get(p)
    if not nb:
        return p in refs
    if p in refs:
        return True
    # cheap overlap test
    return len(refs & nb) > 0

def summarize(name, A, P, sample=None):
    n = len(A)
    idx = np.arange(n)
    if sample and n > sample:
        idx = np.random.RandomState(0).choice(n, sample, replace=False)
    ad = np.array([auth_deg.get(A[i], 0) for i in idx])
    pp = np.array([pap_pop.get(P[i], 0) for i in idx])
    conn = np.array([connected(A[i], P[i]) for i in idx])
    print(f"\n=== {name} (n={n}, sampled={len(idx)}) ===")
    print(f"  author_deg : mean={ad.mean():7.2f} median={np.median(ad):5.0f} "
          f"frac_deg0={np.mean(ad==0):.3f} frac_deg<=2={np.mean(ad<=2):.3f}")
    print(f"  paper_pop  : mean={pp.mean():7.2f} median={np.median(pp):5.0f} "
          f"frac_pop0={np.mean(pp==0):.3f} frac_pop<=2={np.mean(pp<=2):.3f}")
    print(f"  connectivity: frac_connected={conn.mean():.3f} (graph evidence exists)")

# held-out source = train positive edges (this is what we carve select/test from)
summarize("HELD-OUT SOURCE (train positive edges)", ta, tp, sample=40000)
# board test pairs (mix of pos+neg, but the DISTRIBUTION of authors/papers queried is what matters)
summarize("BOARD TEST PAIRS", ea, ep, sample=40000)

# how many test authors / papers are entirely unseen in train?
test_authors = set(ea.tolist()); test_papers = set(ep.tolist())
train_authors = set(ta.tolist()); train_papers = set(tp.tolist())
print(f"\ntest authors unseen in train: {len(test_authors - train_authors)}/{len(test_authors)}")
print(f"test papers  unseen in train: {len(test_papers - train_papers)}/{len(test_papers)}")
