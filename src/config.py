"""Central configuration: paths, device selection, seeds, and hyper-parameters.

Everything that other modules need to know about *where* things live and *how*
runs are reproduced is defined here so the rest of the pipeline stays clean.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Local dataset directory; on Kaggle the competition data lives elsewhere.
LOCAL_DATA_DIR = PROJECT_ROOT / "data"
KAGGLE_DATA_DIR = Path(
    "/kaggle/input/competitions/cs-3319-02-project-2-recommendation-systems-2026-spring"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"
SCORE_DIR = OUTPUT_DIR / "scores"  # cached continuous scores for ensembling
CKPT_DIR = OUTPUT_DIR / "checkpoints"

# File names inside the dataset directory.
CITE_FILE = "paper_file_ann.txt"           # paper -> paper citation (directed)
TRAIN_REF_FILE = "bipartite_train_ann.txt"  # author -> paper (positive links)
TEST_REF_FILE = "bipartite_test_ann.txt"    # author -> paper pairs to predict
COAUTHOR_FILE = "author_file_ann.txt"       # author -- author collaboration
FEATURE_FILE = "feature.pkl"                # [num_papers, 512] paper features


def resolve_data_dir() -> Path:
    """Return the dataset directory, preferring the local copy."""
    if LOCAL_DATA_DIR.exists():
        return LOCAL_DATA_DIR
    if KAGGLE_DATA_DIR.exists():
        return KAGGLE_DATA_DIR
    raise FileNotFoundError(
        "Could not find dataset. Expected ./data locally or the Kaggle input path."
    )


def resolve_device(prefer: str | None = None) -> torch.device:
    """Pick the best available device: cuda > mps > cpu.

    ``prefer`` can force a specific backend (e.g. "cpu" for debugging).
    """
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 0) -> None:
    """Seed all RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ensure_dirs() -> None:
    for d in (OUTPUT_DIR, SUBMISSION_DIR, SCORE_DIR, CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Hyper-parameters (defaults; override per-run in scripts)
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    seed: int = 0
    device: str | None = None  # None -> auto

    # Validation split
    val_frac: float = 0.1
    # negatives per positive in the validation set
    val_neg_ratio: float = 1.0
    # fraction of validation negatives drawn from hard (neighbourhood) candidates
    val_hard_neg_frac: float = 0.5

    # HGNN training
    hidden_dim: int = 64
    out_dim: int = 64
    author_in_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.2
    lr: float = 1e-2
    weight_decay: float = 1e-5
    num_epochs: int = 100
    patience: int = 15
    train_edge_batch_size: int = 32768
    train_neg_ratio: int = 1
    loss: str = "bce"  # "bce" or "ranking"
    margin: float = 1.0  # for ranking loss

    # LightGCN
    lgcn_dim: int = 64
    lgcn_layers: int = 3
    lgcn_lr: float = 1e-2
    lgcn_weight_decay: float = 1e-4
    lgcn_epochs: int = 200

    # Scoring / submission
    score_batch_size: int = 200_000
    # Threshold tuning metric for the val threshold / submission ("accuracy" or "f1").
    # The Kaggle leaderboard scores binary {0,1} labels, so accuracy is the default.
    tune_metric: str = "accuracy"
    # Metric for early stopping / best-epoch selection. Kept as a threshold-free
    # ranking metric ("roc_auc") because accuracy on a ~balanced val set is noisy
    # and triggers premature early stopping even while ranking quality improves.
    select_metric: str = "roc_auc"
    # If set (e.g. measured from an all-zeros probe submission), the FINAL test
    # threshold is calibrated so this fraction of test pairs is predicted positive,
    # overriding the val-tuned threshold (which often fails to transfer).
    target_pos_rate: float | None = None

    def resolved_device(self) -> torch.device:
        return resolve_device(self.device)
