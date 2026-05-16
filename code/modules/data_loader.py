"""UCI Gas Sensor Drift Dataset loader with chronological forward-chaining splits.

Submitted MS used 70:30 random splits inside target batches → future-to-past leakage
(R3.16). This module replaces it with chronological partitions.

Vergara et al. (2012) UCI repository, 13,910 measurements over 10 batches.
"""
from __future__ import annotations
import os
import re
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np

CBRN_LABELS = {1: "CWA-I", 2: "CWA-V", 3: "CWA-N", 4: "CWA-L", 5: "CWA-I", 6: "CWA-B"}


@dataclass
class BatchData:
    batch_id: int                # 1..10 (Vergara batches)
    X: np.ndarray                # (n, 128)
    y: np.ndarray                # (n,) integer 1..6
    order: np.ndarray            # (n,) acquisition index within batch (0..n-1)


def parse_libsvm_line(line: str, n_features: int = 128) -> Tuple[int, np.ndarray]:
    """Vergara batchN.dat format: 'label idx:val idx:val ...' — 128 features per row."""
    parts = line.strip().split()
    label = int(parts[0])
    x = np.zeros(n_features, dtype=np.float32)
    for tok in parts[1:]:
        idx, val = tok.split(":")
        x[int(idx) - 1] = float(val)
    return label, x


def load_batch(path: str, batch_id: int, n_features: int = 128) -> BatchData:
    Xs, ys = [], []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            lab, vec = parse_libsvm_line(line, n_features)
            ys.append(lab)
            Xs.append(vec)
    X = np.stack(Xs)
    y = np.asarray(ys, dtype=np.int64)
    order = np.arange(len(y))
    return BatchData(batch_id=batch_id, X=X, y=y, order=order)


def load_all_batches(raw_dir: str, n_batches: int = 10) -> List[BatchData]:
    out = []
    for b in range(1, n_batches + 1):
        path = os.path.join(raw_dir, f"batch{b}.dat")
        out.append(load_batch(path, b))
    return out


# ------------------------------------------------------------------
# Chronological split — replaces 70:30 random (R3.16)
# ------------------------------------------------------------------
def chronological_split(
    batch: BatchData,
    target_labeled_fraction: float = 0.20,
    test_holdout_fraction: float = 0.30,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict temporal split:
        first  (1 - test_holdout) * target_labeled_fraction → labeled fine-tune
        first  (1 - test_holdout) * (1 - target_labeled)    → unlabeled adaptation pool
        last   test_holdout                                 → held-out test

    Returns (idx_labeled, idx_unlabeled, idx_test) — NO leakage from future to past.
    """
    n = len(batch.y)
    n_test = max(1, int(round(test_holdout_fraction * n)))
    n_train = n - n_test                                # earliest n_train measurements
    n_lab = int(round(target_labeled_fraction * n_train))
    idx_labeled = np.arange(0, n_lab)
    idx_unlabeled = np.arange(n_lab, n_train)
    idx_test = np.arange(n_train, n)
    return idx_labeled, idx_unlabeled, idx_test


def stratified_chronological_split(
    batch: BatchData,
    target_labeled_fraction: float = 0.20,
    test_holdout_fraction: float = 0.30,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class chronological split: within each class, last `test_holdout`
    fraction of measurements is held out, first `labeled_fraction` of remaining
    is labeled. This guarantees each class has both labeled and test samples
    while still respecting temporal order *within* each class.
    """
    rng = rng or np.random.default_rng(0)
    idx_lab, idx_unl, idx_test = [], [], []
    for cls in np.unique(batch.y):
        cls_idx = np.where(batch.y == cls)[0]
        # batch.order matches cls_idx order (acquisition order is preserved)
        n = len(cls_idx)
        n_test = max(1, int(round(test_holdout_fraction * n)))
        n_train = n - n_test
        n_lab = max(1, int(round(target_labeled_fraction * n_train)))
        idx_lab.extend(cls_idx[:n_lab].tolist())
        idx_unl.extend(cls_idx[n_lab:n_train].tolist())
        idx_test.extend(cls_idx[n_train:].tolist())
    return (
        np.array(sorted(idx_lab)),
        np.array(sorted(idx_unl)),
        np.array(sorted(idx_test)),
    )


# ------------------------------------------------------------------
# Feature standardisation per source-batch statistics (no target leakage)
# ------------------------------------------------------------------
def fit_standardiser(X_source: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = X_source.mean(axis=0)
    sigma = X_source.std(axis=0) + 1e-8
    return mu, sigma


def standardise(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (X - mu) / sigma


# ------------------------------------------------------------------
# Feature selection (RF importance on Batch 1) — submitted MS used top-64
# ------------------------------------------------------------------
def select_top_features(
    X: np.ndarray, y: np.ndarray, k: int = 64, seed: int = 42
) -> np.ndarray:
    """Returns indices of the k most important features (RF gini)."""
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
    rf.fit(X, y)
    importances = rf.feature_importances_
    idx = np.argsort(importances)[::-1][:k]
    return np.sort(idx)


# ------------------------------------------------------------------
# Sensor-axis reshape: 128 raw features -> (16 sensors, 8 features)
# matches LiteSensor in_ch=16 (R3.12 response: depth-wise on feature axis,
# point-wise 1x1 mixing across sensor channels).
# ------------------------------------------------------------------
def reshape_for_sensors(X, n_sensors: int = 16, n_feat_per_sensor: int = 8):
    """(N, 128) -> (N, 16, 8). Vergara features are interleaved per-sensor;
    the canonical ordering is feat-major (8 features per sensor, repeated 16 times).
    Original ordering: feat[k=0]_sensor[0], feat[k=1]_sensor[0], ..., feat[k=7]_sensor[0],
                       feat[k=0]_sensor[1], ...
    => reshape((N, 16, 8)) is correct as-is.
    """
    import numpy as np
    assert X.shape[1] == n_sensors * n_feat_per_sensor, \
        f"expected 128 features, got {X.shape[1]}"
    return X.reshape(X.shape[0], n_sensors, n_feat_per_sensor).astype('float32')


def stratified_random_split(batch, target_labeled_fraction=0.20,
                              test_holdout_fraction=0.30, rng=None):
    """Submitted-protocol counterpart: random 70:30 within each target batch.
    This is the inappropriate protocol identified by R1.9 / R3.16 — used only
    for the protocol-sensitivity comparison and Combo-2 strong-teacher
    reproduction."""
    import numpy as np
    rng = rng or np.random.default_rng(0)
    idx_lab, idx_unl, idx_test = [], [], []
    for cls in np.unique(batch.y):
        cls_idx = np.where(batch.y == cls)[0]
        n = len(cls_idx)
        n_test = max(1, int(round(test_holdout_fraction * n)))
        n_train = n - n_test
        n_lab = max(1, int(round(target_labeled_fraction * n_train)))
        rng.shuffle(cls_idx)
        idx_lab.extend(cls_idx[:n_lab].tolist())
        idx_unl.extend(cls_idx[n_lab:n_train].tolist())
        idx_test.extend(cls_idx[n_train:].tolist())
    return (np.array(sorted(idx_lab)),
            np.array(sorted(idx_unl)),
            np.array(sorted(idx_test)))
