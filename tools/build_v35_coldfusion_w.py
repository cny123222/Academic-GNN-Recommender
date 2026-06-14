"""v35 = 0.7*v28 + 0.3*fusion5  (heavier cold-subgroup decorrelation than v34's 1/10).

Held-out fusion-weight sweep: pure v28 DISC_mF1=0.8838 -> w=0.3 peaks at DISC_mF1=0.8922,
DISC_auc=0.9722, full_mF1=0.9559, while the connected subgroup is not hurt. v34 (w~0.1)
scored 0.96219 (new best, but marginal); v35 raises fusion weight to the held-out optimum.
Still 70% proven v28, so downside stays bounded. Fusion board = v33_fusion_board (faithful)."""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

NAME = "v35_coldfusion_w30"
W = 0.30


def main():
    v28 = np.load("outputs/scores/v28_cnsgnn_tuned_pool.npy").astype(float)
    fu = np.load("logs/pool_v33_fusion_board.npz")["seed_scores"].mean(0).astype(float)
    assert len(v28) == len(fu)

    pool = (1 - W) * v28 + W * fu
    bfrac = 0.4952
    thr = threshold_for_pos_rate(pool, bfrac)
    pred_bin = (pool >= thr).astype(np.int64)

    print(f"W_fusion={W}  n={len(pool)}  frac_pred_pos={pred_bin.mean():.4f}  thr={thr:.4f}", flush=True)
    rbin = (v28 >= threshold_for_pos_rate(v28, bfrac)).astype(np.int64)
    print(f"vs v28: corr={float(np.corrcoef(pool, v28)[0,1]):.4f} "
          f"agree={np.mean(rbin == pred_bin):.4f} flips={int(np.sum(rbin != pred_bin))}", flush=True)

    save_scores(NAME, pool)
    path = write_submission(pred_bin, name=NAME)
    print(f"submission -> {path}", flush=True)


if __name__ == "__main__":
    main()
