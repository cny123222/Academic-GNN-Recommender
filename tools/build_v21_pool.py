"""Build the v21 diverse-pool submission.

Mean-pool the per-config TEST ensembles {base, crossview, meta} (3 seeds each,
from tools/predict_cnsgnn.py --save-seed-scores) together with the v20 dropout
ensemble (outputs/scores/v20_cnsgnn.npy), then threshold to the median Phase-A
positive rate. This mirrors the honest held-out winner
{crossview7 + sslw5_7(dropout) + base5 + meta3} = 0.9527 (sharp 0.021).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

NAME = "v21_cnsgnn_pool"


def main():
    members = {}
    fracs = []
    for tag in ("base", "cv", "meta"):
        d = np.load(f"logs/pool_{tag}.npz")
        seeds = d["seed_scores"]                      # (n_seeds, n_test) probabilities
        members[tag] = seeds.mean(0)                  # per-config ensemble (prob mean)
        fracs.append(float(d["bfrac"]))
        print(f"{tag}: {seeds.shape[0]} seeds, bfrac={float(d['bfrac']):.4f}", flush=True)

    v20 = np.load("outputs/scores/v20_cnsgnn.npy")    # dropout ensemble (prob)
    members["v20drop"] = v20
    fracs.append(0.4971)                              # v20 build pos_rate
    print(f"v20drop: ensemble, bfrac=0.4971", flush=True)

    lens = {k: len(v) for k, v in members.items()}
    assert len(set(lens.values())) == 1, f"length mismatch: {lens}"

    pool = np.mean(np.stack(list(members.values())), axis=0)   # equal-weight config-level mean
    bfrac = float(np.median(fracs))
    thr = threshold_for_pos_rate(pool, bfrac)
    pred_bin = (pool >= thr).astype(np.int64)
    sharp = float(np.mean((pool > 0.4) & (pool < 0.6)))

    print(f"\npool members={list(members.keys())}  n_test={len(pool)}", flush=True)
    print(f"pos_rates={[round(f,4) for f in fracs]}  -> median bfrac={bfrac:.4f}", flush=True)
    print(f"frac_pred_pos={pred_bin.mean():.4f}  thr={thr:.4f}  sharp(0.4-0.6)={sharp:.3f}", flush=True)

    save_scores(NAME, pool)
    path = write_submission(pred_bin, name=NAME)
    print(f"submission -> {path}", flush=True)


if __name__ == "__main__":
    main()
