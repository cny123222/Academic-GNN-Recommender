"""HELD-OUT validation of decorrelation strategies, using existing eval_cnsgnn --dump files.

All dumps share the SAME seed=0 three-way split (tst_y identical, 136584 pairs), so we can
combine them offline with NO retraining. Answers the user's question empirically:
  does a decorrelated model (MAGNN) help the CNS champion on held-out F1, and HOW (global
  blend vs gated tie-break in the uncertain band)?

Sanity check first: global-average blend of MAGNN should HURT (mirrors board v22 = 0.95915).
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import _best_macro_f1_threshold, thresholded_metrics  # noqa: E402

LOG = "logs"

# CNS champion held-out pool (closest reconstruction of the v28 family from available dumps)
CNS_MEMBERS = ["crossview3", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"]


def load_tst(tag):
    d = np.load(os.path.join(LOG, f"{tag}.npz"))
    return d["tst"].mean(0), d["tst_y"]


def mf1(y, s, thr):
    return thresholded_metrics(y, s, threshold=thr)["macro_f1"]


def main():
    parts, y_ref = [], None
    for m in CNS_MEMBERS:
        s, y = load_tst(m)
        parts.append(s)
        if y_ref is None:
            y_ref = y
        else:
            assert np.array_equal(y_ref, y), f"label mismatch {m}"
    cns = np.mean(parts, axis=0)
    mag, ym = load_tst("magnn3")
    assert np.array_equal(y_ref, ym), "magnn label mismatch"
    y = y_ref

    # honest threshold: tuned on the champion's own score distribution (proxy for sel-tuned)
    thr_c = _best_macro_f1_threshold(y, cns).threshold
    base = mf1(y, cns, thr_c)
    corr = float(np.corrcoef(cns, mag)[0, 1])
    print(f"n_tst={len(y)}  pos_rate={y.mean():.4f}  corr(cns,magnn)={corr:.4f}")
    print(f"[BASE] CNS-only held-out mF1 = {base:.4f} (thr={thr_c:.3f})")

    thr_m = _best_macro_f1_threshold(y, mag).threshold
    print(f"[ref ] MAGNN-only held-out mF1 = {mf1(y, mag, thr_m):.4f}")

    # --- sanity: global average blend (what v22 did on the board) ---
    print("\n--- GLOBAL blend (expect HURT, mirrors board v22) ---")
    for w in (0.05, 0.10, 0.20):
        blend = (1 - w) * cns + w * mag
        t = _best_macro_f1_threshold(y, blend).threshold
        print(f"  w_magnn={w:.2f}: mF1={mf1(y, blend, t):.4f}  (delta={mf1(y, blend, t)-base:+.4f})")

    # --- GATED tie-break: only inside the CNS uncertain band, take MAGNN's decision ---
    print("\n--- GATED tie-break (CNS elsewhere; MAGNN decides inside |cns-thr|<band) ---")
    cb = (cns >= thr_c).astype(int)
    mb = (mag >= thr_m).astype(int)
    for band in (0.01, 0.02, 0.03, 0.05, 0.08):
        in_band = np.abs(cns - thr_c) < band
        pred = cb.copy()
        pred[in_band] = mb[in_band]
        # macro-F1 on binary preds directly
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        f1p = tp / (tp + 0.5 * (fp + fn)) if (tp + fp + fn) else 0.0
        f1n = tn / (tn + 0.5 * (fp + fn)) if (tn + fp + fn) else 0.0
        g = 0.5 * (f1p + f1n)
        flips = int((pred != cb).sum())
        # how many of the flipped pairs did MAGNN get RIGHT vs the CNS it replaced?
        flipped = in_band & (mb != cb)
        gained = int(((mb == y) & (cb != y) & flipped).sum())
        lost = int(((mb != y) & (cb == y) & flipped).sum())
        print(f"  band={band:.2f}: n_band={int(in_band.sum()):6d} flips={flips:5d} "
              f"mF1={g:.4f} (delta={g-base:+.4f})  flip_correct={gained} flip_wrong={lost} net={gained-lost:+d}")

    # --- GATED blend (soft) inside band instead of hard override ---
    print("\n--- GATED soft-blend (avg cns,magnn ONLY inside band) ---")
    for band in (0.02, 0.05, 0.08):
        in_band = np.abs(cns - thr_c) < band
        sc = cns.copy()
        sc[in_band] = 0.5 * cns[in_band] + 0.5 * mag[in_band]
        t = _best_macro_f1_threshold(y, sc).threshold
        print(f"  band={band:.2f}: mF1={mf1(y, sc, t):.4f} (delta={mf1(y, sc, t)-base:+.4f})")


if __name__ == "__main__":
    main()
