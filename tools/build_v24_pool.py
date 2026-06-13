"""Build the v24 CNS-only diverse-pool submission (v23 extended to 7 seeds + meta_bag).

v24 = v23 composition with each full-data member denoised from 3 -> 7 seeds, plus a
new meta_bag (HGCL meta config, training negatives from neg-seed 300) member:

    {base + crossview(7) + meta(7) + cv_bag(7) + drop_bag(7) + meta_bag(3) + v20-dropout}
    config-level prob mean -> threshold to the median Phase-A pos-rate.

Each config's per-seed test probabilities live in logs/pool_*.npz (seeds 0-2) and
logs/pool_*_ext.npz (seeds 3-6), produced by tools/predict_cnsgnn.py --save-seed-scores.
v20 was saved as a LOGIT-mean ensemble; sigmoid it back to probability scale (the v23
fix) so it does not dominate the equal-weight config mean.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

NAME = "v24_cnsgnn_bag7_pool"


def _member(*paths):
    """Concatenate per-seed scores across the listed npz files; return prob mean + bfrac."""
    seeds = []
    bfrac = None
    for p in paths:
        d = np.load(p)
        seeds.append(d["seed_scores"])
        bfrac = float(d["bfrac"])               # all shards share the config's Phase-A bfrac
    allseeds = np.concatenate(seeds, axis=0)
    return allseeds.mean(0), bfrac, allseeds.shape[0]


def main():
    members = {}
    fracs = []
    spec = {
        "base": ("logs/pool_base.npz",),
        "cv": ("logs/pool_cv.npz", "logs/pool_cv_ext.npz"),
        "meta": ("logs/pool_meta.npz", "logs/pool_meta_ext.npz"),
        "cvbag": ("logs/pool_cvbag.npz", "logs/pool_cvbag_ext.npz"),
        "dropbag": ("logs/pool_dropbag.npz", "logs/pool_dropbag_ext.npz"),
        "metabag": ("logs/pool_metabag.npz",),
    }
    for tag, paths in spec.items():
        m, bf, n = _member(*paths)
        members[tag] = m
        fracs.append(bf)
        print(f"{tag}: {n} seeds, bfrac={bf:.4f}", flush=True)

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

    for ref, rfrac in (("v23_cnsgnn_bag_pool", 0.4950), ("v21_cnsgnn_pool", 0.4950)):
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
