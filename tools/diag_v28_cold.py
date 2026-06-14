#!/usr/bin/env python
"""Where does the champion (v28) put its predicted-positives on the BOARD?
If connectivity ~= prediction, the model is basically using 'connected->yes', which
misses the board's disconnected cold-start positives. Group board scores by
connectivity & paper popularity and show predicted-positive rate per group."""
import numpy as np
from collections import defaultdict

def load_edges(path):
    a, p = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            x, y = line.split()[:2]
            a.append(int(x)); p.append(int(y))
    return np.array(a), np.array(p)

ta, tp = load_edges("data/bipartite_train_ann.txt")
ea, ep = load_edges("data/bipartite_test_ann.txt")
ca, cb = load_edges("data/paper_file_ann.txt")

s = np.load("outputs/scores/v28_cnsgnn_tuned_pool.npy").astype(float)
assert len(s) == len(ea), f"score len {len(s)} != test len {len(ea)}"

auth_deg = defaultdict(int); pap_pop = defaultdict(int); a2p = defaultdict(set)
for a, p in zip(ta, tp):
    auth_deg[a]+=1; pap_pop[p]+=1; a2p[a].add(p)
pnb = defaultdict(set)
for x, y in zip(ca, cb):
    pnb[x].add(y); pnb[y].add(x)

# threshold v28 to pos_rate 0.495 (the deployed regime)
thr = np.quantile(s, 1 - 0.495)
pred = s >= thr
print(f"v28 thr={thr:.4f}  overall pred_pos_rate={pred.mean():.4f}")

n = len(ea)
conn = np.zeros(n, dtype=bool)
pop = np.array([pap_pop.get(ep[i], 0) for i in range(n)])
for i in range(n):
    a, p = ea[i], ep[i]
    refs = a2p.get(a)
    if refs:
        if p in refs or (pnb.get(p) and len(refs & pnb[p]) > 0):
            conn[i] = True

print("\n=== by connectivity ===")
for name, m in [("connected", conn), ("disconnected", ~conn)]:
    print(f"  {name:13s} frac={m.mean():.3f}  pred_pos_rate={pred[m].mean():.4f}  "
          f"mean_score={s[m].mean():.4f}")

print("\n=== by paper popularity (train citations) ===")
bins = [(-1,0),(0,2),(2,8),(8,30),(30,1e9)]
labels = ["pop=0(unseen)","pop 1-2","pop 3-8","pop 9-30","pop>30"]
for (lo,hi),lab in zip(bins,labels):
    m = (pop>lo)&(pop<=hi)
    if m.sum()==0: continue
    print(f"  {lab:14s} frac={m.mean():.3f}  pred_pos_rate={pred[m].mean():.4f}  "
          f"mean_score={s[m].mean():.4f}  conn_frac={conn[m].mean():.3f}")
