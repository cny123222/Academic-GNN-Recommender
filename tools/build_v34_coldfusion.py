"""v34 = proven v28 pool + fusion5 (MAGNN decorrelation) as a cold-subgroup booster.

Subgroup diagnostics showed the leaderboard is decided by the DISCONNECTED cold-start
pairs (58% of the board), where all CNS variants agree-and-fail. fusion5 (MAGNN concat-
fusion) decorrelates exactly there: held-out DISC_mF1 rises 0.8857 -> 0.8882 and DISC_auc
0.9669 -> 0.9691 when added to v28, while full-test mF1 0.9538 -> 0.9552. v34 is a strict
SUPERSET of v28 (low downside) deployed with the SAME mean-agg + pos-rate-threshold recipe.
Fusion board scores come from v33_fusion_board (the faithful early-stopped deployment,
corr 0.9686 with v28; the broken v32 at 0.71 is NOT used)."""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

NAME = "v34_coldfusion_pool"

MEMBERS = [
    ("base", "logs/pool_base.npz"),
    ("cv", "logs/pool_cv.npz"),
    ("meta", "logs/pool_meta.npz"),
    ("cvbag", "logs/pool_cvbag.npz"),
    ("dropbag", "logs/pool_dropbag.npz"),
    ("semknn20", "logs/pool_semknn20.npz"),
    ("cvep", "logs/pool_cvep.npz"),
    ("cvbig", "logs/pool_cvbig.npz"),
]


def main():
    parts, fracs = [], []
    for tag, path in MEMBERS:
        d = np.load(path)
        s = d["seed_scores"]
        parts.append(s.mean(0)); fracs.append(float(d["bfrac"]))
        print(f"{tag}: {s.shape[0]} seeds bfrac={float(d['bfrac']):.4f}", flush=True)

    v20 = np.load("outputs/scores/v20_cnsgnn.npy")
    parts.append(1.0 / (1.0 + np.exp(-v20))); fracs.append(0.4971)
    print("v20drop: ensemble (logit->prob) bfrac=0.4971", flush=True)

    # NEW cold-subgroup booster: fusion5 (faithful v33 deployment)
    fz = np.load("logs/pool_v33_fusion_board.npz")["seed_scores"]
    fmean = fz.mean(0)
    parts.append(fmean)
    print(f"fusion5: {fz.shape[0]} seeds mean={fmean.mean():.4f} (cold-subgroup decorrelator)", flush=True)

    lens = {i: len(p) for i, p in enumerate(parts)}
    assert len(set(lens.values())) == 1, f"length mismatch: {lens}"

    pool = np.mean(np.stack(parts), axis=0)
    bfrac = float(np.median(fracs))                     # threshold from CNS members (fusion has none)
    thr = threshold_for_pos_rate(pool, bfrac)
    pred_bin = (pool >= thr).astype(np.int64)
    sharp = float(np.mean((pool > 0.4) & (pool < 0.6)))

    print(f"\nn_members={len(parts)}  n_test={len(pool)}  median bfrac={bfrac:.4f}", flush=True)
    print(f"frac_pred_pos={pred_bin.mean():.4f}  thr={thr:.4f}  sharp(0.4-0.6)={sharp:.3f}", flush=True)

    v28 = np.load("outputs/scores/v28_cnsgnn_tuned_pool.npy").astype(float)
    rbin = (v28 >= threshold_for_pos_rate(v28, 0.4952)).astype(np.int64)
    corr = float(np.corrcoef(pool, v28)[0, 1])
    print(f"vs v28: corr={corr:.4f} agree={np.mean(rbin == pred_bin):.4f} "
          f"flips={int(np.sum(rbin != pred_bin))}", flush=True)

    save_scores(NAME, pool)
    path = write_submission(pred_bin, name=NAME)
    print(f"submission -> {path}", flush=True)


if __name__ == "__main__":
    main()
