#!/usr/bin/env python
"""How many TRAIN positive edges are 'naturally cold' (disconnected even with the full
graph, except for the edge itself)? These are the train analogue of the board's
disconnected cold-start positives and can serve as a board-matched validation set."""
import numpy as np
from collections import defaultdict

def load_edges(path):
    a, p = [], []
    with open(path) as f:
        for line in f:
            line=line.strip()
            if not line: continue
            x,y=line.split()[:2]; a.append(int(x)); p.append(int(y))
    return np.array(a), np.array(p)

ta, tp = load_edges("data/bipartite_train_ann.txt")
ca, cb = load_edges("data/paper_file_ann.txt")

a2p = defaultdict(set); pap_pop = defaultdict(int)
for a,p in zip(ta,tp):
    a2p[a].add(p); pap_pop[p]+=1
pnb = defaultdict(set)
for x,y in zip(ca,cb):
    pnb[x].add(y); pnb[y].add(x)

# a train edge (a,p) is 'cold/disconnected' if, ignoring the (a,p) edge itself, author a
# has NO other path: a cites no citation-neighbor of p (and p has no other structure linking).
cold = 0; n = len(ta)
rng = np.random.RandomState(0)
idx = rng.choice(n, min(n, 200000), replace=False)
for i in idx:
    a, p = ta[i], tp[i]
    refs = a2p[a] - {p}            # author's other citations
    nb = pnb.get(p, set())
    if len(refs & nb) == 0:        # no citation-neighbor bridge
        cold += 1
print(f"sampled {len(idx)} train positives: naturally-cold (no bridge) = {cold} ({cold/len(idx):.3f})")
# popularity breakdown of cold positives
