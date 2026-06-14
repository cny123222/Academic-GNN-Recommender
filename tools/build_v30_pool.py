"""Build v30 = the ALL-TUNED, UNDILUTED pool (the user's 're-tune everything' idea, optimal form).

Every member is the WINNING-recipe (--max-epochs 80 --lr 1e-3 or h256/heads4) version of a distinct
config axis -- NO default/weak members to dilute. The held-out tight pool of tuned configs was 0.9532
(+0.0010 vs champion 0.9522). This is the definitive board test of whether undiluted tuning transfers.

Members (all full-data, tuned):
  base_t / meta_t / cvbag_t / dropbag_t  (P16 retune, ep80/lr1e-3, distinct ssl/neg-seed axes)
  cv_ep (ep80/lr1e-3) / cv_big (h256/heads4)  (P13)
  semknn20  (cold-start axis, kept -- it was the one board-confirmed decorrelation win)
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

NAME = "v30_cnsgnn_alltuned_pool"

MEMBERS = [
    ("base_t", "logs/pool_base_t.npz"),
    ("meta_t", "logs/pool_meta_t.npz"),
    ("cvbag_t", "logs/pool_cvbag_t.npz"),
    ("dropbag_t", "logs/pool_dropbag_t.npz"),
    ("cv_ep", "logs/pool_cvep.npz"),
    ("cv_big", "logs/pool_cvbig.npz"),
    ("semknn20", "logs/pool_semknn20.npz"),
]


def main():
    parts, fracs = [], []
    for tag, path in MEMBERS:
        d = np.load(path)
        s = d["seed_scores"]
        parts.append(s.mean(0)); fracs.append(float(d["bfrac"]))
        print(f"{tag}: {s.shape[0]} seeds bfrac={float(d['bfrac']):.4f}", flush=True)

    lens = {i: len(p) for i, p in enumerate(parts)}
    assert len(set(lens.values())) == 1, f"length mismatch: {lens}"

    pool = np.mean(np.stack(parts), axis=0)
    # fix the threshold at the board-validated pos-rate (0.4952, same as v25/v28) so this tests the
    # TUNING effect, not a confounded calibration change.
    bfrac = 0.4952
    print(f"(member pos-rate median={float(np.median(fracs)):.4f}; thresholding at fixed {bfrac})",
          flush=True)
    thr = threshold_for_pos_rate(pool, bfrac)
    pred_bin = (pool >= thr).astype(np.int64)
    sharp = float(np.mean((pool > 0.4) & (pool < 0.6)))

    print(f"\nn_members={len(parts)}  n_test={len(pool)}  median bfrac={bfrac:.4f}", flush=True)
    print(f"frac_pred_pos={pred_bin.mean():.4f}  thr={thr:.4f}  sharp(0.4-0.6)={sharp:.3f}", flush=True)

    for ref, rfrac in (("v28_cnsgnn_tuned_pool", 0.4952), ("v25_cnsgnn_semknn_pool", 0.4952)):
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
