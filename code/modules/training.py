"""Source-domain training loop for all neural baselines.

Standard supervised training on (Batch 1) source data with stratified validation
holdout. AdamW + cosine schedule + early stopping on val accuracy.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TrainResult:
    history: list
    best_state: dict
    best_val_acc: float


def train_supervised(
    model: nn.Module,
    X_tr, y_tr, X_val, y_val,
    epochs: int = 100, lr: float = 1e-3, batch_size: int = 64,
    weight_decay: float = 1e-4, device: str = "cpu", verbose: bool = False,
) -> TrainResult:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    Xtr = torch.as_tensor(X_tr, dtype=torch.float32, device=device)
    ytr = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    Xv  = torch.as_tensor(X_val, dtype=torch.float32, device=device)
    yv  = torch.as_tensor(y_val, dtype=torch.long, device=device)

    n = Xtr.size(0)
    history, best_acc, best_state = [], 0.0, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        ep_loss = 0.0; nb = 0
        for i in range(0, n, batch_size):
            sel = perm[i:i + batch_size]
            logits = model(Xtr[sel])
            if isinstance(logits, tuple):
                logits = logits[0]
            loss = F.cross_entropy(logits, ytr[sel])
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += float(loss.item()); nb += 1
        sched.step()
        model.eval()
        with torch.no_grad():
            logits_v = model(Xv)
            if isinstance(logits_v, tuple):
                logits_v = logits_v[0]
            acc_v = float((logits_v.argmax(-1) == yv).float().mean().item())
        history.append({"epoch": ep, "train_loss": ep_loss / max(1, nb), "val_acc": acc_v})
        if verbose and ep % 10 == 0:
            print(f"  ep{ep:3d}  loss={history[-1]['train_loss']:.4f}  val_acc={acc_v:.4f}")
        if acc_v > best_acc:
            best_acc = acc_v
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return TrainResult(history=history, best_state=best_state, best_val_acc=best_acc)


def predict(model: nn.Module, X, device: str = "cpu", batch_size: int = 256) -> np.ndarray:
    model = model.to(device).eval()
    X = torch.as_tensor(X, dtype=torch.float32, device=device)
    out = []
    with torch.no_grad():
        for i in range(0, X.size(0), batch_size):
            logits = model(X[i:i + batch_size])
            if isinstance(logits, tuple):
                logits = logits[0]
            out.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(out)


def predict_proba(model: nn.Module, X, device: str = "cpu", batch_size: int = 256) -> np.ndarray:
    model = model.to(device).eval()
    X = torch.as_tensor(X, dtype=torch.float32, device=device)
    out = []
    with torch.no_grad():
        for i in range(0, X.size(0), batch_size):
            logits = model(X[i:i + batch_size])
            if isinstance(logits, tuple):
                logits = logits[0]
            out.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out)
