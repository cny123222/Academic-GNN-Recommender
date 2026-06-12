"""Build the v23 CNS-only diverse-pool submission.

v22 post-mortem (public 0.95915 vs v21 0.96187): held-out pool gains transfer 1:1
ONLY when members share the same held-out->public transfer bonus. The CNS-GNN
family carries a ~+0.009 public bonus (0.9527 -> 0.96187); concat-fusion MAGNN
transfers ~1:1 with NO bonus (0.9443 -> 0.944 public, v12), so giving it 40%
pool weight dragged v22 toward the no-bonus level. v23 therefore keeps ONLY
CNS-family members, all built with the v21-validated Phase-A/B protocol:

    {crossview + dropout(v20) + base + meta + cv_bag + drop_bag}
    config-level prob mean -> honest held-out 0.9544 (sharp 0.024), +0.0017 vs v21.

The two NEW members are negative-sample bagging variants (training negatives
redrawn with a different RNG stream; --neg-seed): same architecture, same
public-transfer behaviour, decorrelated errors.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

NAME = "v23_cnsgnn_bag_pool"


def main():
    members = {}
    fracs = []
    for tag, path in (("base", "logs/pool_base.npz"), ("cv", "logs/pool_cv.npz"),
                      ("meta", "logs/pool_meta.npz"), ("cvbag", "logs/pool_cvbag.npz"),
                      ("dropbag", "logs/pool_dropbag.npz")):
        d = np.load(path)
        seeds = d["seed_scores"]                      # (n_seeds, n_test) probabilities
        members[tag] = seeds.mean(0)
        fracs.append(float(d["bfrac"]))
        print(f"{tag}: {seeds.shape[0]} seeds, bfrac={float(d['bfrac']):.4f}", flush=True)

    # v20 was saved as a LOGIT-mean ensemble (range +-10); sigmoid it back to the probability
    # scale so it does not dominate the equal-weight mean (the held-out pool analysis that this
    # build mirrors was done entirely on probabilities).
    v20 = np.load("outputs/scores/v20_cnsgnn.npy")
    members["v20drop"] = 1.0 / (1.0 + np.exp(-v20))
    fracs.append(0.4971)                              # v20 build pos_rate
    print("v20drop: ensemble (logit->prob), bfrac=0.4971", flush=True)

    lens = {k: len(v) for k, v in members.items()}
    assert len(set(lens.values())) == 1, f"length mismatch: {lens}"

    pool = np.mean(np.stack(list(members.values())), axis=0)   # equal-weight config-level mean
    bfrac = float(np.median(fracs))
    thr = threshold_for_pos_rate(pool, bfrac)
    pred_bin = (pool >= thr).astype(np.int64)
    sharp = float(np.mean((pool > 0.4) & (pool < 0.6)))

    print(f"\npool members={list(members.keys())}  n_test={len(pool)}", flush=True)
    print(f"pos_rates={[round(f, 4) for f in fracs]}  -> median bfrac={bfrac:.4f}", flush=True)
    print(f"frac_pred_pos={pred_bin.mean():.4f}  thr={thr:.4f}  sharp(0.4-0.6)={sharp:.3f}", flush=True)

    for ref, rfrac in (("v21_cnsgnn_pool", 0.4950), ("v22_cnsgnn_magnn_pool", 0.4952)):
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
