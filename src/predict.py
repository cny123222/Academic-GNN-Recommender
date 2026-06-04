"""Scoring helpers, score caching, and Kaggle submission writing."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import config


def score_in_batches(
    score_fn: Callable[[np.ndarray], np.ndarray],
    pairs: np.ndarray,
    batch_size: int = 200_000,
    verbose: bool = True,
) -> np.ndarray:
    """Apply ``score_fn`` to ``pairs`` (N, 2) in chunks; returns (N,) scores."""
    n = len(pairs)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        out[start:end] = np.asarray(score_fn(pairs[start:end]), dtype=np.float64)
        if verbose:
            print(f"  scored {end}/{n}", end="\r")
    if verbose:
        print()
    return out


def save_scores(name: str, scores: np.ndarray) -> Path:
    """Cache continuous test scores (for later ensembling)."""
    config.ensure_dirs()
    path = config.SCORE_DIR / f"{name}.npy"
    np.save(path, scores.astype(np.float32))
    return path


def load_scores(name: str) -> np.ndarray:
    return np.load(config.SCORE_DIR / f"{name}.npy")


def save_val(name: str, val_scores: np.ndarray, val_labels: np.ndarray) -> None:
    """Cache a model's validation scores (and the shared labels) for ensembling."""
    config.ensure_dirs()
    np.save(config.SCORE_DIR / f"{name}_val.npy", val_scores.astype(np.float32))
    np.save(config.SCORE_DIR / "val_labels.npy", val_labels.astype(np.int64))


def load_val(name: str) -> np.ndarray:
    return np.load(config.SCORE_DIR / f"{name}_val.npy")


def load_val_labels() -> np.ndarray:
    return np.load(config.SCORE_DIR / "val_labels.npy")


def binarize(scores: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(scores) >= threshold).astype(np.int64)


def write_submission(predicted: np.ndarray, name: str = "submission") -> Path:
    """Write a ``Index,Predicted`` CSV in test-pair order."""
    config.ensure_dirs()
    predicted = np.asarray(predicted).astype(np.int64).ravel()
    df = pd.DataFrame(
        {"Index": np.arange(len(predicted), dtype=np.int64), "Predicted": predicted}
    )
    path = config.SUBMISSION_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def make_submission(
    scores: np.ndarray,
    threshold: float,
    name: str = "submission",
) -> tuple[Path, dict]:
    """Binarize scores at ``threshold`` and write the submission CSV."""
    pred = binarize(scores, threshold)
    path = write_submission(pred, name=name)
    stats = {
        "threshold": float(threshold),
        "num_pred_pos": int(pred.sum()),
        "frac_pred_pos": float(pred.mean()),
        "path": str(path),
    }
    return path, stats
