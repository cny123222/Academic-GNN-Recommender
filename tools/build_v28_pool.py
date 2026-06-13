"""Build v28 = the proven v25 champion pool + the two tuned winners (cv_ep, cv_big).

v25 (board 0.96216) = base/cv/meta/cvbag/dropbag/semknn20/v20drop. P12 found two configs that beat the
champion on held-out AND are sharper (board-transfer correlate): cv_ep (epochs 80, lr 1e-3 -> 0.9527)
and cv_big (hidden 256, heads 4 -> 0.9526). The 3-axis tight pool cv_ep+cv_big+semknn = 0.9531 held-out
(+0.0009 vs champion). v28 adds the two deployed winners to the proven v25 base so the pool is pulled
toward the stronger, sharper members while keeping the validated cold-start axis and bagging diversity.
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

NAME = "v28_cnsgnn_tuned_pool"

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

    lens = {i: len(p) for i, p in enumerate(parts)}
    assert len(set(lens.values())) == 1, f"length mismatch: {lens}"

    pool = np.mean(np.stack(parts), axis=0)
    bfrac = float(np.median(fracs))
    thr = threshold_for_pos_rate(pool, bfrac)
    pred_bin = (pool >= thr).astype(np.int64)
    sharp = float(np.mean((pool > 0.4) & (pool < 0.6)))

    print(f"\nn_members={len(parts)}  n_test={len(pool)}  median bfrac={bfrac:.4f}", flush=True)
    print(f"frac_pred_pos={pred_bin.mean():.4f}  thr={thr:.4f}  sharp(0.4-0.6)={sharp:.3f}", flush=True)

    for ref, rfrac in (("v25_cnsgnn_semknn_pool", 0.4952),):
        p = f"outputs/scores/{ref}.npy"
        if os.path.exists(p):
            r = np.load(p)
            rbin = (r >= threshold_for_pos_rate(r, rfrac)).astype(np.int64)
            corr = float(np.corrcoef(pool, r)[0, 1])
            print(f"vs {ref}: corr={corr:.4f} agree={np.mean(rbin == pred_bin):.4f} "
                  f"flips={int(np.sum(rbin != pred_bin))}", flush=True)

    save_scores(NAME, pool)
    path = write_submission(pred_bin, name=NAME)
    print(f"submission -> {path}", flush=True)


if __name__ == "__main__":
    main()
