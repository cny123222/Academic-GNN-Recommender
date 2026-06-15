"""Estimate the board's DISCONNECTED-region positive rate WITHOUT labels.

Board facts (measurable): overall pos rate ~0.4952, disconnected share ~0.583.
Model-free decomposition: if negatives are random author-paper pairs (board
construction), almost all are disconnected. Measure on held-out:
  q_neg_disc = P(disconnected | random negative)           ~0.99
  q_pos_disc = P(disconnected | real positive, edge removed)
then for board with pos rate p and disc share D:
  D = p * q_pos_disc + (1-p) * q_neg_disc
solve / cross-check, and the disconnected-region positive rate is
  P(pos | disconnected) = p*q_pos_disc / D.
"""
from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")
from src.data import load_raw  # noqa: E402

raw = load_raw(); P = raw.num_papers
refs = raw.train_refs.astype(np.int64)
rng = np.random.default_rng(0)

a2p = defaultdict(set)
for a, p in refs:
    a2p[int(a)].add(int(p))
pnb = defaultdict(set)
for x, y in np.asarray(raw.citation).astype(np.int64):
    pnb[int(x)].add(int(y)); pnb[int(y)].add(int(x))


def connected(a, p, exclude_direct=False):
    r = a2p.get(a)
    if not r:
        return False
    if (not exclude_direct) and p in r:
        return True
    nb = pnb.get(p)
    if not nb:
        return False
    # overlap excluding the direct edge p itself
    return len(r & nb) > 0


# q_neg_disc: random negative pairs
N = 200000
ra = rng.integers(0, raw.num_authors, size=N)
rp = rng.integers(0, P, size=N)
neg_conn = np.mean([connected(int(a), int(p)) for a, p in zip(ra, rp)])
print(f"P(connected | random negative) = {neg_conn:.4f}  -> q_neg_disc = {1-neg_conn:.4f}", flush=True)

# q_pos_disc: real positives, checking connectivity WITHOUT the direct edge
idx = rng.choice(len(refs), size=N, replace=False)
pos_conn = np.mean([connected(int(refs[i, 0]), int(refs[i, 1]), exclude_direct=True) for i in idx])
print(f"P(connected | real positive, edge removed) = {pos_conn:.4f}  -> q_pos_disc = {1-pos_conn:.4f}", flush=True)

p = 0.4952; D_board = 0.583
q_neg_disc = 1 - neg_conn; q_pos_disc = 1 - pos_conn
D_implied = p * q_pos_disc + (1 - p) * q_neg_disc
disc_pos_rate = p * q_pos_disc / D_implied
print(f"\nimplied disc_share = {D_implied:.4f}  (board measured ~{D_board})", flush=True)
print(f"=> DISCONNECTED-region positive rate P(pos|disc) = {disc_pos_rate:.4f}", flush=True)
conn_pos_rate = p * (1 - q_pos_disc) / (1 - D_implied)
print(f"=> CONNECTED-region   positive rate P(pos|conn) = {conn_pos_rate:.4f}", flush=True)
