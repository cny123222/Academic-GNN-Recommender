"""Track A: build a test-matched validation set and re-score models on it.

Hypothesis (supported by public 0.896 >> hard-val 0.80, and the v5 features that
helped hard-val but hurt public): the Kaggle test set uses RANDOM negatives, so a
val set with random negatives ("val_random") should track the leaderboard far
better than our hard-negative val. This script:

  1. builds val_random (same held-out positives, 100% random negatives) and caches
     the pairs + labels under outputs/scores/;
  2. fits every structural/content baseline on split.train_pos and caches its
     val_random scores (so the fusion model + ensemble can use them);
  3. prints, per feature, hard-val macro-F1 vs val_random macro-F1 -- the
     contrast that reveals which signals only help on the (wrong) hard distribution.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.baselines import BASELINES  # noqa: E402
from src.data import load_raw  # noqa: E402
from src.features import FUSION_FEATURES  # noqa: E402
from src.metrics import _best_macro_f1_threshold, ranking_metrics  # noqa: E402
from src.predict import (  # noqa: E402
    load_val,
    load_val_labels,
    save_val_random,
    save_val_random_meta,
)
from src.splits import make_val_random  # noqa: E402


def _macro_f1(y, scores):
    return _best_macro_f1_threshold(y, scores).value


def main():
    cfg = config.Config()
    config.ensure_dirs()
    config.set_seed(cfg.seed)
    raw = load_raw()

    train_pos, vr_pairs, vr_y = make_val_random(raw, cfg)
    save_val_random_meta(vr_pairs, vr_y)
    print(f"val_random built: pairs={len(vr_pairs)} pos_rate={vr_y.mean():.3f} "
          f"(train_pos={len(train_pos)})")

    # try to load the cached hard-val labels for the side-by-side comparison
    try:
        hard_y = load_val_labels()
        have_hard = True
    except FileNotFoundError:
        have_hard = False

    print(f"\n{'feature':22s} {'hard-val mF1':>12s} {'val_random mF1':>15s} "
          f"{'vr_roc_auc':>11s}")
    print("-" * 64)
    rows = []
    for name in FUSION_FEATURES:
        b = BASELINES[name]()
        b.fit(raw, train_pos)
        vr_scores = np.asarray(b.score(vr_pairs), dtype=np.float64)
        save_val_random(name, vr_scores)
        vr_mf1 = _macro_f1(vr_y, vr_scores)
        vr_auc = ranking_metrics(vr_y, vr_scores)["roc_auc"]

        hard_mf1 = float("nan")
        if have_hard:
            try:
                hv = load_val(name)
                if len(hv) == len(hard_y):
                    hard_mf1 = _macro_f1(hard_y, hv)
            except FileNotFoundError:
                pass
        rows.append((name, hard_mf1, vr_mf1, vr_auc))
        print(f"{name:22s} {hard_mf1:12.4f} {vr_mf1:15.4f} {vr_auc:11.4f}")

    print("\nNote: features whose val_random mF1 is much lower than hard-val mF1 "
          "are hard-negative-specific and likely hurt on the (random-neg) test.")


if __name__ == "__main__":
    main()
