"""Evaluation utilities — accuracy, macro-F1, Bootstrap CI, Cohen's d, Wilcoxon, ECE.

All Step-4 outputs use these. Seeds, CI, effect-size required (Step 4 GATE-4).
"""
from __future__ import annotations
from typing import Iterable
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from scipy.stats import wilcoxon


def accuracy(y_true, y_pred) -> float:
    return float(accuracy_score(y_true, y_pred))


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro"))


def per_class_metrics(y_true, y_pred, labels=None) -> dict:
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {"precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(), "support": s.tolist()}


# ------------------------------------------------------------------
def bootstrap_ci(values: np.ndarray, n: int = 1000, ci: float = 0.95, seed: int = 42):
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        idx = rng.integers(0, len(values), len(values))
        means.append(values[idx].mean())
    a = (1 - ci) / 2
    lo, hi = np.quantile(means, [a, 1 - a])
    return float(np.mean(values)), float(lo), float(hi)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Pooled-SD Cohen's d. a, b are paired or independent same-sized samples."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    pooled = np.sqrt(((a.std(ddof=1) ** 2) + (b.std(ddof=1) ** 2)) / 2 + 1e-12)
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


def paired_wilcoxon(a, b) -> dict:
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if np.allclose(a, b):
        return {"statistic": 0.0, "p_value": 1.0, "n_pairs": int(len(a))}
    stat, p = wilcoxon(a, b, alternative="two-sided", zero_method="zsplit")
    return {"statistic": float(stat), "p_value": float(p), "n_pairs": int(len(a))}


# ------------------------------------------------------------------
def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """ECE for R3.15."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf >= bins[i]) & (conf < bins[i + 1])
        if m.sum():
            acc_bin = correct[m].mean()
            conf_bin = conf[m].mean()
            ece += (m.mean()) * abs(acc_bin - conf_bin)
    return float(ece)


# ------------------------------------------------------------------
# Sanity checks (Step 4 system prompt requirement)
# ------------------------------------------------------------------
def sanity_random_baseline(n_classes: int, accuracy_value: float, tol: float = 0.05) -> dict:
    """Random baseline ≈ 1/K — fails if observed accuracy ≪ or ≫ chance."""
    expected = 1.0 / n_classes
    return {
        "expected": expected,
        "observed": accuracy_value,
        "passed": abs(accuracy_value - expected) < tol,
    }


def sanity_monotonicity(values_per_step: list[float], expected_direction: str = "down") -> dict:
    """Under NC, accuracy should *not* increase with later target batches."""
    arr = np.asarray(values_per_step)
    # average pairwise step
    diffs = np.diff(arr)
    if expected_direction == "down":
        passed = (diffs.mean() <= 0)
    else:
        passed = (diffs.mean() >= 0)
    return {"trend": float(diffs.mean()), "passed": bool(passed)}


def sanity_cross_condition(metric_a: float, metric_b: float, max_gap: float = 0.30) -> dict:
    """Same model on two related conditions should not differ by > max_gap."""
    return {"gap": abs(metric_a - metric_b), "passed": abs(metric_a - metric_b) < max_gap}
