"""KD-DM v4 — feature-level distillation + T/α grid + progressive KD.

Loss = α · CE(y, ŷ_student) + (1-α) · T² · KL(σ(z_t/T) || σ(z_s/T)) + β · L2(feat_t, feat_s)
                                                                       ^^^^^^^^^^^^^^^^^^^^^^^
                                                                     NEW: penultimate-layer L2

Progressive epochs: schedule = [10, 20, 30] over 3 stages with increasing LR floor decay.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def kd_loss_logits(student_logits, teacher_logits, T):
    p_t = F.log_softmax(teacher_logits / T, dim=-1)
    p_s = F.log_softmax(student_logits / T, dim=-1)
    return F.kl_div(p_s, p_t, reduction="batchmean", log_target=True) * (T * T)


def feature_l2(feat_s, feat_t):
    """L2 distance on penultimate features (GAP output)."""
    return F.mse_loss(feat_s, feat_t)


def fine_tune_kd_dm_v4(
    teacher, student,
    X_lab, y_lab, X_unl,
    epochs_schedule=(10, 15, 15),   # progressive: 3 stages, total 40
    alpha=0.7, beta=0.5, T=2.0,
    lr_max=2e-3, batch_size=32,
    device="cpu",
    pseudo_label_threshold=0.0,
):
    """Returns (student, history_dict)."""
    teacher = teacher.to(device).eval()
    student = student.to(device).train()
    for p in teacher.parameters():
        p.requires_grad_(False)

    X_all = torch.cat([X_lab, X_unl], dim=0).to(device)
    n_lab = X_lab.size(0)
    if pseudo_label_threshold > 0:
        with torch.no_grad():
            t_out = teacher(X_all)
            t_logits = t_out[0] if isinstance(t_out, tuple) else t_out
            probs = F.softmax(t_logits, dim=-1)
            conf, pseudo = probs.max(dim=-1)
        y_all = pseudo
        mask_lab = conf >= pseudo_label_threshold
    else:
        y_all = torch.cat([y_lab, torch.zeros(len(X_unl), dtype=torch.long)]).to(device)
        mask_lab = torch.cat([torch.ones(n_lab, dtype=torch.bool),
                              torch.zeros(len(X_unl), dtype=torch.bool)]).to(device)

    total_ep = sum(epochs_schedule)
    opt = torch.optim.AdamW(student.parameters(), lr=lr_max, weight_decay=1e-4)
    n = X_all.size(0)
    history = {"ce": [], "kd": [], "feat": [], "lr": []}
    ep_global = 0
    for stage, n_ep in enumerate(epochs_schedule):
        stage_lr_max = lr_max * (0.5 ** stage)   # stage 0: lr_max, stage 1: lr_max/2, ...
        for ep_in_stage in range(n_ep):
            t = ep_in_stage / max(1, n_ep)
            lr = stage_lr_max * (1.0 - 0.5 * t)   # gentle linear decay within stage
            for g in opt.param_groups:
                g["lr"] = lr
            perm = torch.randperm(n)
            ce_acc = kd_acc = feat_acc = 0.0
            nb = 0
            for i in range(0, n, batch_size):
                sel = perm[i:i + batch_size]
                xb = X_all[sel]; yb = y_all[sel]; mb = mask_lab[sel]
                # Teacher forward (get logits AND features)
                with torch.no_grad():
                    t_out = teacher(xb)
                    if isinstance(t_out, tuple):
                        t_logits, t_feat = t_out[0], t_out[1]
                    else:
                        t_logits, t_feat = t_out, None
                # Student forward
                s_out = student(xb)
                if isinstance(s_out, tuple):
                    s_logits, s_feat = s_out[0], s_out[1]
                else:
                    s_logits, s_feat = s_out, None

                # CE on labeled subset
                if mb.any():
                    ce = F.cross_entropy(s_logits[mb], yb[mb])
                else:
                    ce = torch.tensor(0.0, device=device)
                # KD on logits
                kd = kd_loss_logits(s_logits, t_logits, T)
                # Feature L2
                if t_feat is not None and s_feat is not None:
                    feat = feature_l2(s_feat, t_feat)
                else:
                    feat = torch.tensor(0.0, device=device)
                loss = alpha * ce + (1 - alpha) * kd + beta * feat
                opt.zero_grad(); loss.backward(); opt.step()
                ce_acc += float(ce); kd_acc += float(kd); feat_acc += float(feat); nb += 1
            history["ce"].append(ce_acc / max(1, nb))
            history["kd"].append(kd_acc / max(1, nb))
            history["feat"].append(feat_acc / max(1, nb))
            history["lr"].append(lr)
            ep_global += 1
    return student, history
