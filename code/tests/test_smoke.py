"""Smoke tests — fast (<30 s) checks that the core pipeline is operational.

Designed to be CI-friendly (GitHub Actions). Does NOT require the UCI or
Wörner datasets to be downloaded — uses small synthetic data.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _set_seed(seed: int = 17) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---- data_loader ----------------------------------------------------------
def test_reshape_for_sensors_shape() -> None:
    from modules import data_loader as DL
    X = np.random.randn(10, 128).astype(np.float32)
    out = DL.reshape_for_sensors(X)
    assert out.shape == (10, 16, 8)


def test_chronological_split_no_leakage() -> None:
    from modules import data_loader as DL
    _set_seed()
    fake = DL.BatchData(
        batch_id=1,
        X=np.random.randn(60, 128).astype(np.float32),
        y=np.tile(np.arange(1, 7), 10),
        order=np.arange(60),
    )
    il, iu, ite = DL.stratified_chronological_split(
        fake, target_labeled_fraction=0.20, test_holdout_fraction=0.30,
        rng=np.random.default_rng(0),
    )
    # Per-class chronological invariant: max(labeled) < min(test)
    for cls in np.unique(fake.y):
        lab = il[fake.y[il] == cls]
        tst = ite[fake.y[ite] == cls]
        if len(lab) and len(tst):
            assert lab.max() < tst.min(), f"leakage in class {cls}"


# ---- models ---------------------------------------------------------------
@pytest.mark.parametrize("name,in_ch,seq_len,expect_max_params", [
    ("litesensor",       16, 8,   10_000),
    ("inceptiontime1d",  16, 8,   50_000),
    ("resnet1d",         16, 8,  300_000),
    ("mobilenet1d",      16, 8,  250_000),
])
def test_model_forward_pass(name: str, in_ch: int, seq_len: int,
                              expect_max_params: int) -> None:
    from modules import models as M
    model = M.build(name, n_classes=6, in_ch=in_ch)
    n_params = M.count_parameters(model)
    assert n_params < expect_max_params, (name, n_params)
    out = model(torch.randn(4, in_ch, seq_len))
    if isinstance(out, tuple):
        out = out[0]
    assert out.shape == (4, 6)


# ---- compression ----------------------------------------------------------
def test_compression_breakdown_75_split() -> None:
    """Precision scaling must give exactly ~75% reduction (4-to-1 ratio)."""
    from modules import models as M
    from modules import compression as C
    model = M.LiteSensorNet(in_ch=16, n_classes=6, widths=(32, 64, 64))
    pruned = C.structured_l1_prune(model, sparsity=0.20)
    bd = C.precision_vs_sparsity_breakdown(model, pruned)
    assert bd["precision_reduction_pct"] == 75.0, bd
    assert 5.0 < bd["sparsity_reduction_pct"] < 30.0, bd
    assert bd["size_fp32_kB"] > bd["size_int8_only_kB"] > bd["size_int8_pruned_kB"]


# ---- evaluate -------------------------------------------------------------
def test_bootstrap_ci_returns_three_floats() -> None:
    from modules import evaluate as EV
    vals = np.array([0.9, 0.91, 0.93, 0.92, 0.89])
    m, lo, hi = EV.bootstrap_ci(vals, n=100, ci=0.95, seed=0)
    assert lo <= m <= hi


def test_cohens_d_positive_for_clear_separation() -> None:
    from modules import evaluate as EV
    a = np.full(20, 0.95)
    b = np.full(20, 0.80)
    d = EV.cohens_d(a, b)
    assert d > 5, d   # essentially zero variance, huge effect


def test_wilcoxon_signed_rank() -> None:
    from modules import evaluate as EV
    rng = np.random.default_rng(0)
    a = rng.normal(0.95, 0.02, 20)
    b = rng.normal(0.85, 0.02, 20)
    res = EV.paired_wilcoxon(a, b)
    assert res["p_value"] < 0.01


def test_ece_calibration_known_perfect() -> None:
    from modules import evaluate as EV
    probs = np.eye(6)[np.arange(6).repeat(10)]   # 60 one-hot predictions
    y_true = np.arange(6).repeat(10)
    ece = EV.expected_calibration_error(probs, y_true, n_bins=5)
    assert ece < 0.10


# ---- 1-epoch end-to-end ---------------------------------------------------
def test_one_epoch_training_runs() -> None:
    from modules import models as M
    from modules import training as TR
    _set_seed()
    model = M.LiteSensorNet(in_ch=16, n_classes=6, widths=(32, 64, 64), return_features=True)
    X = np.random.randn(30, 16, 8).astype(np.float32)
    y = (np.arange(30) % 6).astype(np.int64)
    res = TR.train_supervised(model, X[:24], y[:24], X[24:], y[24:],
                              epochs=1, lr=1e-3, batch_size=8, device="cpu")
    assert isinstance(res.best_val_acc, float)
    assert 0.0 <= res.best_val_acc <= 1.0
