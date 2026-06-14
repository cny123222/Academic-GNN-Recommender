"""Pool-member ablation on the held-out split (does any member DRAG DOWN the pool?).

All eval_cnsgnn/--dump files share the same seed=0 three-way split, so we can combine member
mean-over-seed probabilities offline. We:
  1. score the current v28-equivalent pool,
  2. leave-one-out: remove each member, measure held-out tst mF1,
  3. greedy FORWARD selection (add the member that most improves SELECT mF1) -> the honest best subset.

Threshold is always tuned on SELECT and reported on TEST (no oracle leak).
"""
from __future__ import annotations
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import _best_macro_f1_threshold, thresholded_metrics  # noqa: E402

# candidate members (held-out dumps). The first block ~ the v28 pool family; the rest are extra axes.
CANDIDATES = [
    "crossview3", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big",
    "meta_bag3", "cv_bag3b", "cv_neg3", "cv_neg4", "cv_drop4", "cv_sslw1", "cv_ref",
    "h192", "prop3", "relfusion5", "cv_hettree", "sslw5_7", "focal7", "citonly3",
]
V28 = ["crossview3", "meta3", "cv_bag3", "drop_bag3", "cv_sem20_3", "cv_ep", "cv_big"]


def load():
    sel, tst, sy, ty = {}, {}, None, None
    keep = []
    for m in CANDIDATES:
        p = f"logs/{m}.npz"
        if not os.path.exists(p):
            continue
        d = np.load(p)
        sel[m] = d["sel"].mean(0); tst[m] = d["tst"].mean(0)
        if sy is None:
            sy, ty = d["sel_y"], d["tst_y"]
        keep.append(m)
    return sel, tst, sy, ty, keep


def mf1_sel_tst(members, sel, tst, sy, ty):
    ps = np.mean([sel[m] for m in members], axis=0)
    pt = np.mean([tst[m] for m in members], axis=0)
    thr = _best_macro_f1_threshold(sy, ps).threshold
    return (thresholded_metrics(sy, ps, threshold=thr)["macro_f1"],
            thresholded_metrics(ty, pt, threshold=thr)["macro_f1"])


def main():
    sel, tst, sy, ty, keep = load()
    print(f"loaded {len(keep)} member dumps")

    base_members = [m for m in V28 if m in keep]
    bs, bt = mf1_sel_tst(base_members, sel, tst, sy, ty)
    print(f"\n[v28-equiv pool, {len(base_members)} members] SEL={bs:.4f} TST={bt:.4f}")

    print("\n--- LEAVE-ONE-OUT from the v28-equiv pool (TST mF1; + = removing it HELPS) ---")
    for m in base_members:
        sub = [x for x in base_members if x != m]
        s, t = mf1_sel_tst(sub, sel, tst, sy, ty)
        print(f"  drop {m:12s}: SEL={s:.4f} TST={t:.4f}  dTST={t-bt:+.4f}")

    print("\n--- GREEDY forward selection over ALL candidates (pick by SEL, report TST) ---")
    chosen, cur_sel = [], -1.0
    while True:
        best = (cur_sel, None)
        for m in keep:
            if m in chosen:
                continue
            s, _ = mf1_sel_tst(chosen + [m], sel, tst, sy, ty)
            if s > best[0]:
                best = (s, m)
        if best[1] is None:
            break
        chosen.append(best[1]); cur_sel = best[0]
        _, t = mf1_sel_tst(chosen, sel, tst, sy, ty)
        print(f"  +{best[1]:12s} -> {len(chosen)} members  SEL={cur_sel:.4f} TST={t:.4f}")
    gs, gt = mf1_sel_tst(chosen, sel, tst, sy, ty)
    print(f"\n[greedy best, {len(chosen)} members] SEL={gs:.4f} TST={gt:.4f}  (vs v28-equiv TST {bt:.4f}, "
          f"dTST={gt-bt:+.4f})")
    print("greedy set:", chosen)


if __name__ == "__main__":
    main()
