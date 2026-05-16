"""E: ECE before/after temperature scaling on LiteSensor (Batch 1, 5 seeds).

Goal: bring ECE from ~0.12 (not well-calibrated) below the 0.10 threshold
typical of safety-critical applications via post-hoc temperature scaling.
"""
import os, sys, csv, math
sys.path.insert(0, ".")
import numpy as np
import torch
import torch.nn.functional as F
from modules import data_loader as DL
from modules import models as M
from modules import evaluate as EV

OUT = "../data_results/e_ece_tempscale"
os.makedirs(OUT, exist_ok=True)


def fit_temperature(logits_val: np.ndarray, y_val: np.ndarray, max_iter=300, lr=0.01):
    """Optimize T > 0 via log-T parameterization to minimize NLL on val."""
    logits = torch.as_tensor(logits_val, dtype=torch.float32)
    y = torch.as_tensor(y_val, dtype=torch.long)
    logT = torch.tensor(0.5, requires_grad=True)   # T = exp(logT), init T=1.65
    opt = torch.optim.LBFGS([logT], lr=lr, max_iter=max_iter)
    def closure():
        opt.zero_grad()
        T = torch.exp(logT)
        loss = F.cross_entropy(logits / T, y)
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.exp(logT.detach()))


def train_quick(Xt, yt, Xv, yv, epochs=100):
    """Train LiteSensor with our standard recipe (no temp scaling)."""
    model = M.LiteSensorNet(in_ch=1, n_classes=6, widths=(32,64,64),
                              dropout=0.30, kernel=3, return_features=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-4)
    bs = 16; n = Xt.size(0); best_v = 0.0; best_state = None
    for ep in range(epochs):
        lr_now = 3e-3 * (0.5 * (1 + math.cos(math.pi * ep / epochs)) if ep >= 10 else (ep+1)/10)
        for g in opt.param_groups: g["lr"] = lr_now
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            sel = perm[i:i+bs]
            out = model(Xt[sel])
            if isinstance(out, tuple): out = out[0]
            loss = F.cross_entropy(out, yt[sel], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            o = model(Xv)
            if isinstance(o, tuple): o = o[0]
            va = float((o.argmax(-1) == yv).float().mean())
        if va > best_v:
            best_v = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def main():
    raw = "../data/raw/gas_drift/Dataset/batch1.dat"
    if not os.path.exists(raw):
        raw = "../../data/raw/gas_drift/Dataset/batch1.dat"
    b1 = DL.load_batch(raw, 1)
    top = DL.select_top_features(b1.X, b1.y, k=64, seed=42)
    X64 = b1.X[:, top]

    csv_path = os.path.join(OUT, "ece_before_after_temp.csv")
    fh = open(csv_path, "w", newline="")
    w = csv.writer(fh)
    w.writerow(["seed", "ECE_pre_tempscale", "T_optimal", "ECE_post_tempscale", "test_acc"])

    for seed in [17, 42, 113, 271, 314]:
        np.random.seed(seed); torch.manual_seed(seed)
        idx = np.random.permutation(len(b1.y))
        n_test = int(0.30 * len(b1.y))
        Xte, yte = X64[idx[:n_test]], b1.y[idx[:n_test]]
        Xtr, ytr = X64[idx[n_test:]], b1.y[idx[n_test:]]
        mu = Xtr.mean(0); sigma = Xtr.std(0)+1e-8
        Xtr_s = (Xtr-mu)/sigma; Xte_s = (Xte-mu)/sigma
        perm = np.random.permutation(len(ytr)); v_ = int(0.20*len(perm))
        Xt = torch.as_tensor(Xtr_s[perm[v_:], None, :].astype(np.float32))
        yt = torch.as_tensor(ytr[perm[v_:]]-1, dtype=torch.long)
        Xv = torch.as_tensor(Xtr_s[perm[:v_], None, :].astype(np.float32))
        yv = torch.as_tensor(ytr[perm[:v_]]-1, dtype=torch.long)
        Xte_t = torch.as_tensor(Xte_s[:, None, :].astype(np.float32))
        yte_z = yte - 1

        model = train_quick(Xt, yt, Xv, yv, epochs=100)
        model.eval()
        with torch.no_grad():
            out_v = model(Xv)
            if isinstance(out_v, tuple): out_v = out_v[0]
            logits_v = out_v.numpy()
            out_t = model(Xte_t)
            if isinstance(out_t, tuple): out_t = out_t[0]
            logits_t = out_t.numpy()
        probs_pre = np.exp(logits_t - logits_t.max(1, keepdims=True))
        probs_pre /= probs_pre.sum(1, keepdims=True)
        ece_pre = EV.expected_calibration_error(probs_pre, yte_z, n_bins=15)

        T = fit_temperature(logits_v, yv.numpy())
        scaled = logits_t / T
        probs_post = np.exp(scaled - scaled.max(1, keepdims=True))
        probs_post /= probs_post.sum(1, keepdims=True)
        ece_post = EV.expected_calibration_error(probs_post, yte_z, n_bins=15)
        acc = float((probs_pre.argmax(1) == yte_z).mean())
        w.writerow([seed, round(ece_pre,4), round(T,4), round(ece_post,4), round(acc,4)])
        fh.flush()
        print(f"  seed={seed}  ECE_pre={ece_pre:.4f}  T*={T:.4f}  ECE_post={ece_post:.4f}  acc={acc:.4f}")
    fh.close()
    print(f"\nWrote: {csv_path}")


if __name__ == "__main__":
    main()
