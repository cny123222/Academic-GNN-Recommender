"""Build the v25 submission = v23 CNS pool + the semantic-kNN cold-start member.

v23 (public 0.96209) is an equal-weight config-mean of 6 CNS-family members. The semantic-kNN
member (--semknn 20, deployed to logs/pool_semknn20.npz) is the best single config on held-out
(0.9527 vs champion 0.9522), sharp (0.020 -> carries the public bonus), and decorrelated on a NEW
axis (cold-start / content-as-structure) that the citation/coauthor/cociteauthor members don't cover.
Held-out pool is saturated at 0.9544 either way, but the v21 evidence is that a genuinely new
decorrelation axis can transfer to the board even when held-out pooling is flat. This adds it as a
7th equal-weight member; downside is bounded because the member shares the CNS public-transfer bonus.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

NAME = "v25_cnsgnn_semknn_pool"


def main():
    members = {}
    fracs = []
    for tag, path in (("base", "logs/pool_base.npz"), ("cv", "logs/pool_cv.npz"),
                      ("meta", "logs/pool_meta.npz"), ("cvbag", "logs/pool_cvbag.npz"),
                      ("dropbag", "logs/pool_dropbag.npz"), ("semknn20", "logs/pool_semknn20.npz")):
        d = np.load(path)
        seeds = d["seed_scores"]
        members[tag] = seeds.mean(0)
        fracs.append(float(d["bfrac"]))
        print(f"{tag}: {seeds.shape[0]} seeds, bfrac={float(d['bfrac']):.4f}", flush=True)

    v20 = np.load("outputs/scores/v20_cnsgnn.npy")
    members["v20drop"] = 1.0 / (1.0 + np.exp(-v20))
    fracs.append(0.4971)
    print("v20drop: ensemble (logit->prob), bfrac=0.4971", flush=True)

    lens = {k: len(v) for k, v in members.items()}
    assert len(set(lens.values())) == 1, f"length mismatch: {lens}"

    pool = np.mean(np.stack(list(members.values())), axis=0)
    bfrac = float(np.median(fracs))
    thr = threshold_for_pos_rate(pool, bfrac)
    pred_bin = (pool >= thr).astype(np.int64)
    sharp = float(np.mean((pool > 0.4) & (pool < 0.6)))

    print(f"\npool members={list(members.keys())}  n_test={len(pool)}", flush=True)
    print(f"pos_rates={[round(f, 4) for f in fracs]}  -> median bfrac={bfrac:.4f}", flush=True)
    print(f"frac_pred_pos={pred_bin.mean():.4f}  thr={thr:.4f}  sharp(0.4-0.6)={sharp:.3f}", flush=True)

    for ref, rfrac in (("v23_cnsgnn_bag_pool", 0.4950),):
        p = f"outputs/scores/{ref}.npy"
        if os.path.exists(p):
            r = np.load(p)
            corr = float(np.corrcoef(pool, r)[0, 1])
            agree = float(np.mean((r >= threshold_for_pos_rate(r, rfrac)) == pred_bin))
            print(f"vs {ref}: score corr={corr:.4f}  label agreement={agree:.4f}", flush=True)

    save_scores(NAME, pool)
    path = write_submission(pred_bin, name=NAME)
    print(f"submission -> {path}", flush=True)


if __name__ == "__main__":
    main()
