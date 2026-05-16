"""KD-DM (proposed) and DRCA-fair (R1.4 fairness) drift compensation.

Variants:
    KD-DM-supervised-X%      : labeled fraction X of target batch (X ∈ {5,10,20})
    KD-DM-unsupervised       : no labels, pseudo-labels from teacher conf ≥ τ
    DRCA-fair                : DRCA receives the SAME labeled fraction as KD-DM
    NC                       : No-compensation source-only baseline

Loss:
    L_total = α · L_CE(y, ŷ_s) + (1 − α) · T² · L_KL( σ(z_t / T), σ(z_s / T) )
"""
from __future__ import annotations
import copy
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------
def kd_loss(student_logits, teacher_logits, T: float) -> torch.Tensor:
    p_t = F.log_softmax(teacher_logits / T, dim=-1)
    p_s = F.log_softmax(student_logits / T, dim=-1)
    return F.kl_div(p_s, p_t, reduction="batchmean", log_target=True) * (T * T)


def composite_loss(student_logits, teacher_logits, y_lab, mask_lab, alpha: float, T: float):
    if mask_lab.any():
        ce = F.cross_entropy(student_logits[mask_lab], y_lab[mask_lab])
    else:
        ce = torch.tensor(0.0, device=student_logits.device)
    kd = kd_loss(student_logits, teacher_logits, T)
    return alpha * ce + (1 - alpha) * kd, ce.item(), kd.item()


# ------------------------------------------------------------------
def fine_tune_kd_dm(
    teacher: nn.Module,
    student: nn.Module,
    X_lab, y_lab, X_unl,
    epochs: int = 30, alpha: float = 0.5, T: float = 4.0,
    lr: float = 1e-3, batch_size: int = 32,
    pseudo_label_threshold: float = 0.0,   # >0 → unsupervised mode
    device: str = "cpu",
):
    teacher = teacher.to(device).eval()
    student = student.to(device).train()
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)

    X_all = torch.cat([X_lab, X_unl], dim=0).to(device)
    if pseudo_label_threshold > 0:
        # Unsupervised variant: drop hard labels, use teacher pseudo-labels above τ
        with torch.no_grad():
            t_logits = teacher(X_all)
            if isinstance(t_logits, tuple):
                t_logits = t_logits[0]
            probs = F.softmax(t_logits, dim=-1)
            conf, pseudo = probs.max(dim=-1)
        y_all = pseudo
        mask_lab = conf >= pseudo_label_threshold
    else:
        y_all = torch.cat([y_lab, torch.zeros(len(X_unl), dtype=torch.long)]).to(device)
        mask_lab = torch.cat([torch.ones(len(X_lab), dtype=torch.bool),
                              torch.zeros(len(X_unl), dtype=torch.bool)]).to(device)

    n = X_all.size(0)
    history = []
    for ep in range(epochs):
        perm = torch.randperm(n)
        ep_ce, ep_kd, nb = 0.0, 0.0, 0
        for i in range(0, n, batch_size):
            sel = perm[i:i + batch_size]
            xb = X_all[sel]
            yb = y_all[sel]
            mb = mask_lab[sel]
            with torch.no_grad():
                t_out = teacher(xb)
                if isinstance(t_out, tuple):
                    t_out = t_out[0]
            s_out = student(xb)
            if isinstance(s_out, tuple):
                s_out = s_out[0]
            loss, ce, kd = composite_loss(s_out, t_out, yb, mb, alpha, T)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_ce += ce; ep_kd += kd; nb += 1
        history.append({"epoch": ep, "ce": ep_ce / max(1, nb), "kd": ep_kd / max(1, nb)})
    return student, history


# ------------------------------------------------------------------
# DRCA-fair : Domain Regularised Component Analysis with the SAME labeled
# fraction as KD-DM. Original DRCA (Zhang et al. 2018) is unsupervised but is
# applied here in a fair, labeled-augmented form for protocol parity (R1.4).
# This is a practical implementation; for the published comparison the original
# DRCA implementation by Zhang et al. should also be benchmarked.
# ------------------------------------------------------------------
def drca_fair_adapt(
    classifier_fn,                      # fits .fit(X, y).predict(X)
    feature_extractor: nn.Module,       # frozen teacher / source encoder
    X_source, y_source,
    X_lab_target, y_lab_target,
    X_unl_target,
    device: str = "cpu",
):
    """Fair DRCA: align target features to source via PCA-whitened mean shift,
    then train a classifier on the union of (source, labeled target) features."""
    import numpy as np
    feature_extractor = feature_extractor.to(device).eval()

    def feat(x):
        with torch.no_grad():
            out = feature_extractor(torch.as_tensor(x, dtype=torch.float32, device=device))
            return (out[1] if isinstance(out, tuple) else out).cpu().numpy()

    Fs  = feat(X_source)
    Flt = feat(X_lab_target)
    Fut = feat(X_unl_target)

    # Mean-shift correction (a simplified DRCA: zero-mean source, zero-mean target)
    mu_s = Fs.mean(axis=0, keepdims=True)
    mu_t = np.concatenate([Flt, Fut], axis=0).mean(axis=0, keepdims=True)
    shift = mu_s - mu_t
    Flt = Flt + shift
    Fut = Fut + shift

    X_train = np.concatenate([Fs, Flt], axis=0)
    y_train = np.concatenate([y_source, y_lab_target], axis=0)
    clf = classifier_fn().fit(X_train, y_train)
    return clf, shift
