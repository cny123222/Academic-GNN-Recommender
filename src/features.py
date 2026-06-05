"""Structural / content feature matrices for the SEAL-style fusion decoder.

SEAL (arXiv:1802.09691) shows that node-embedding GNNs cannot represent pairwise
structural heuristics (common neighbours, Adamic-Adar, ...). Rather than bolting
them on via a post-hoc linear ensemble (our v3), we feed the per-pair heuristics
directly into the HGNN decoder so the network learns a non-linear fusion of
latent (embedding) + explicit (content) + structural features in one model.

This module builds an ``(N, F)`` feature matrix for an arbitrary set of
``(author, paper)`` pairs by fitting the existing baselines on the training
positives and scoring the pairs. For the 2M test pairs we instead reuse the
already-cached baseline test scores (``outputs/scores/<name>.npy``).
"""
from __future__ import annotations

import numpy as np

from .baselines import BASELINES
from .data import RawData

# Order is fixed so train/val/test columns always line up. These are the
# heuristics that carried real signal in the v3 ensemble + the new feature bank.
FUSION_FEATURES: list[str] = [
    "common_neighbors",
    "adamic_adar",
    "resource_allocation",
    "jaccard",
    "metapath_cite2",
    "pref_attach",
    "feat_sim_max",
    "feature_sim",
    "popularity",
]


def fit_baselines(raw: RawData, train_pos: np.ndarray,
                  names: list[str] | None = None) -> dict:
    """Fit each named baseline on ``train_pos`` (val positives must be excluded)."""
    names = names or FUSION_FEATURES
    fitted = {}
    for name in names:
        b = BASELINES[name]()
        b.fit(raw, train_pos)
        fitted[name] = b
    return fitted


def feature_matrix(fitted: dict, pairs: np.ndarray,
                   names: list[str] | None = None) -> np.ndarray:
    """Score ``pairs`` with each fitted baseline -> ``(len(pairs), F)`` matrix."""
    names = names or FUSION_FEATURES
    cols = [np.asarray(fitted[n].score(pairs), dtype=np.float64) for n in names]
    return np.stack(cols, axis=1)


def test_feature_matrix(names: list[str] | None = None) -> np.ndarray:
    """Assemble the test feature matrix from the already-cached baseline scores.

    The cached ``<name>.npy`` test scores were produced by ``run baseline`` fit
    on the same ``split.train_pos``, so they are consistent with a freshly fit
    train/val matrix.
    """
    from .predict import load_scores

    names = names or FUSION_FEATURES
    cols = [np.asarray(load_scores(n), dtype=np.float64) for n in names]
    return np.stack(cols, axis=1)


def standardizer(train_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean/std from the TRAIN matrix (applied to val/test, no leak)."""
    mean = train_mat.mean(axis=0)
    std = train_mat.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def apply_standardizer(mat: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (mat - mean[None, :]) / std[None, :]
