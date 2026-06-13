"""Build a maximally-diverse CNS mega-ensemble (v27).

Rationale: held-out pool is non-discriminative (pinned at 0.9544 for every variant), but the board
varies (0.96187 -> 0.96216) and the single biggest *real* board jump of the campaign was v21->v23
(+0.00022) via CNS bagging diversity. We have many already-deployed full-data CNS members sitting
unused (seed-extended + neg-seed-bagged variants from the v24 overnight build). This pools ALL of them
equal-weight + both semantic-kNN cold-start members. More decorrelated CNS members = more bagging
diversity = the lever that historically transferred to the board, at ZERO new compute. Sharpness is
preserved because every member is individually sharp (averaging sharp members stays sharp).
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

NAME = "v27_cnsgnn_mega_pool"

# every available full-data CNS member (seed- and neg-seed-diverse) + cold-start axis
MEMBERS = [
    ("base", "logs/pool_base.npz"),
    ("cv", "logs/pool_cv.npz"),
    ("cv_ext", "logs/pool_cv_ext.npz"),
    ("meta", "logs/pool_meta.npz"),
    ("meta_ext", "logs/pool_meta_ext.npz"),
    ("cvbag", "logs/pool_cvbag.npz"),
    ("cvbag_ext", "logs/pool_cvbag_ext.npz"),
    ("dropbag", "logs/pool_dropbag.npz"),
    ("dropbag_ext", "logs/pool_dropbag_ext.npz"),
    ("metabag", "logs/pool_metabag.npz"),
    ("semknn10", "logs/pool_semknn10.npz"),
    ("semknn20", "logs/pool_semknn20.npz"),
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

    print(f"\nn_members={len(parts)}  n_test={len(pool)}", flush=True)
    print(f"median bfrac={bfrac:.4f}  frac_pred_pos={pred_bin.mean():.4f}  thr={thr:.4f}  "
          f"sharp(0.4-0.6)={sharp:.3f}", flush=True)

    for ref, rfrac in (("v23_cnsgnn_bag_pool", 0.4950), ("v25_cnsgnn_semknn_pool", 0.4952)):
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
