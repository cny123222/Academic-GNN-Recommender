"""Build the GATED-fusion board submission: v28 everywhere EXCEPT the uncertain band, where the
decorrelated CNS+MAGNN fusion model decides.

Held-out (tools/eval_gate.py, sel-tuned band) result: gated fusion = +0.0014 mF1 over the CNS pool,
REPLICATED across two independent fusion dumps. This is the only strategy that beat the held-out
ceiling (tuning combos topped out at +0.0010 and v31 actually regressed on the board). The gate only
touches the ~3% of pairs nearest the champion threshold, leaving the confident 97% as v28 (so it does
NOT dilute like the global-average v22 that crashed to 0.95915).

Band is defined by QUANTILE (nearest-to-threshold fraction), because the board champion's score
calibration differs from the held-out pool's; the held-out winning band 0.05 captured ~2.7% of pairs.
"""
from __future__ import annotations
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import threshold_for_pos_rate  # noqa: E402
from src.predict import write_submission, save_scores  # noqa: E402

POS = 0.4952


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.027, help="fraction of pairs nearest the champion "
                    "threshold to hand to the fusion model (held-out winner ~2.7%)")
    ap.add_argument("--fusion", default="outputs/scores/v32_fusion_board.npy")
    ap.add_argument("--name", default="v32_gated_fusion")
    args = ap.parse_args()

    v28 = np.load("outputs/scores/v28_cnsgnn_tuned_pool.npy").astype(float)
    if os.path.exists(args.fusion):
        fus = np.load(args.fusion).astype(float)
    else:
        d = np.load("logs/pool_fusion.npz"); fus = d["seed_scores"].mean(0).astype(float)
    assert len(v28) == len(fus), f"len mismatch {len(v28)} vs {len(fus)}"

    thr_c = threshold_for_pos_rate(v28, POS)
    thr_f = threshold_for_pos_rate(fus, POS)
    cb = (v28 >= thr_c).astype(np.int64)
    fb = (fus >= thr_f).astype(np.int64)

    # band = the args.frac of pairs with the smallest |v28 - thr_c|
    margin = np.abs(v28 - thr_c)
    cut = np.quantile(margin, args.frac)
    in_band = margin <= cut
    pred = cb.copy()
    pred[in_band] = fb[in_band]

    flips = int((pred != cb).sum())
    print(f"corr(v28,fus)={np.corrcoef(v28, fus)[0,1]:.4f}")
    print(f"band frac={args.frac:.3f} -> n_band={int(in_band.sum())} ({100*in_band.mean():.2f}%) "
          f"cut|margin|<={cut:.4f}")
    print(f"flips vs v28={flips}  final pos_rate={pred.mean():.4f} (v28 {cb.mean():.4f})")

    save_scores(args.name, pred.astype(float))
    path = write_submission(pred, name=args.name)
    print(f"submission -> {path}")


if __name__ == "__main__":
    main()
