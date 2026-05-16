"""T3: PTQ vs QAT under sensor drift (Batches 8, 9, 10 of UCI).

QAT (Quantization-Aware Training) inserts fake-quant ops during the last K
fine-tuning epochs so the model learns to be robust to INT8 rounding.
PTQ applies quantization post-hoc only.

Method:
    1. Train LiteSensor on Batch 1 (paper setup, 100 epochs, 5 seeds).
    2. PTQ branch: directly quantize weights to INT8 simulation (clip to int8 range).
    3. QAT branch: fine-tune the model for additional 30 epochs with fake-quant ops
       (simulated via straight-through estimator on weight rounding).
    4. Evaluate both on Batches 8, 9, 10 (last-third drift batches).

Outputs:
    results/t3_qat/raw_qat_vs_ptq.csv
"""
import argparse, csv, math, sys, time, copy
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from modules import data_loader as DL
from modules import models as M
from modules import evaluate as EV

OUT = ROOT / "results" / "t3_qat"
OUT.mkdir(parents=True, exist_ok=True)


def cosine_warmup(ep, total, warmup, lr_max):
    if ep < warmup: return lr_max * (ep+1) / warmup
    t = (ep - warmup) / (total - warmup)
    return lr_max * 0.5 * (1 + math.cos(math.pi * t))


def fake_quant_int8(w, n_bits=8):
    """Symmetric per-tensor weight quantization (simulated)."""
    qmax = 2 ** (n_bits - 1) - 1
    scale = w.abs().max() / qmax + 1e-8
    q = torch.round(w / scale).clamp(-qmax, qmax)
    return q * scale


def apply_ptq(model):
    """Apply post-training quantization (in-place, fake INT8) to all Conv1d/Linear weights."""
    qmodel = copy.deepcopy(model)
    with torch.no_grad():
        for mod in qmodel.modules():
            if isinstance(mod, (torch.nn.Conv1d, torch.nn.Linear)) and mod.weight is not None:
                mod.weight.copy_(fake_quant_int8(mod.weight))
    return qmodel


class STEQuantize(torch.autograd.Function):
    """Straight-through estimator for fake INT8 weight quantization."""
    @staticmethod
    def forward(ctx, w):
        qmax = 127
        scale = w.abs().max() / qmax + 1e-8
        q = torch.round(w / scale).clamp(-qmax, qmax) * scale
        return q
    @staticmethod
    def backward(ctx, g): return g


def qat_finetune(model, Xt, yt, Xv, yv, epochs=30, bs=16, lr_max=5e-4):
    """Fine-tune with fake-quant on weights during training."""
    model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=5e-4)
    n = Xt.size(0); best_v = 0.0; best = None
    for ep in range(epochs):
        for g in opt.param_groups: g["lr"] = cosine_warmup(ep, epochs, 3, lr_max)
        # Apply fake-quant by wrapping weights
        orig_weights = {}
        for name, mod in model.named_modules():
            if isinstance(mod, (torch.nn.Conv1d, torch.nn.Linear)) and mod.weight is not None:
                orig_weights[name] = mod.weight.data.clone()
                mod.weight.data = STEQuantize.apply(mod.weight)
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            sel = perm[i:i+bs]
            out = model(Xt[sel])
            if isinstance(out, tuple): out = out[0]
            loss = F.cross_entropy(out, yt[sel], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        # restore for val (eval is on quantized weights)
        model.eval()
        with torch.no_grad():
            qmodel = apply_ptq(model)
            o = qmodel(Xv)
            if isinstance(o, tuple): o = o[0]
            va = float((o.argmax(-1) == yv).float().mean())
        if va > best_v:
            best_v = va; best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best: model.load_state_dict(best)
    return apply_ptq(model), best_v


def train_litesensor(Xt, yt, Xv, yv, epochs=100, bs=16, lr_max=3e-3):
    model = M.LiteSensorNet(in_ch=1, n_classes=6, widths=(32,64,64), dropout=0.30, kernel=3, return_features=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=5e-4)
    n = Xt.size(0); best_v = 0.0; best = None
    for ep in range(epochs):
        for g in opt.param_groups: g["lr"] = cosine_warmup(ep, epochs, 10, lr_max)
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
            best_v = va; best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    return model


def predict(model, X, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, X.size(0), bs):
            o = model(X[i:i+bs])
            if isinstance(o, tuple): o = o[0]
            out.append(o.argmax(-1).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17,42,113")
    ap.add_argument("--batches", default="8,9,10")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    target_batches = [int(b) for b in args.batches.split(",")]

    batches = DL.load_all_batches(str(ROOT / "data" / "raw" / "gas_drift" / "Dataset"), n_batches=10)
    b1 = batches[0]
    top = DL.select_top_features(b1.X, b1.y, k=64, seed=42)

    out_csv = OUT / "raw_qat_vs_ptq.csv"
    fh = out_csv.open("a", newline="")
    w = csv.writer(fh)
    if out_csv.stat().st_size == 0:
        w.writerow(["seed","target_batch","quant_mode","acc","f1","n_test","t_train_s"])

    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        Xb1_64 = b1.X[:, top]
        idx = np.random.permutation(len(b1.y))
        n_test = int(0.30 * len(b1.y))
        Xte_b1, yte_b1 = Xb1_64[idx[:n_test]], b1.y[idx[:n_test]]
        Xtr, ytr = Xb1_64[idx[n_test:]], b1.y[idx[n_test:]]
        mu = Xtr.mean(0); sigma = Xtr.std(0) + 1e-8
        Xtr_s = (Xtr - mu) / sigma
        p = np.random.permutation(len(ytr)); v = int(0.20*len(p))
        Xv = torch.as_tensor(Xtr_s[p[:v], None, :].astype(np.float32))
        yv = torch.as_tensor(ytr[p[:v]] - 1, dtype=torch.long)
        Xt = torch.as_tensor(Xtr_s[p[v:], None, :].astype(np.float32))
        yt = torch.as_tensor(ytr[p[v:]] - 1, dtype=torch.long)

        # Source-trained float32 model
        t0 = time.time()
        model_f32 = train_litesensor(Xt, yt, Xv, yv, epochs=100)
        # PTQ: 즉시 fake INT8
        model_ptq = apply_ptq(model_f32)
        # QAT: 30 epochs fine-tune with fake-quant
        model_qat, _ = qat_finetune(model_f32, Xt, yt, Xv, yv, epochs=30, lr_max=5e-4)
        dt = time.time() - t0

        # Evaluate both on drift batches
        for bid in target_batches:
            b_tgt = batches[bid-1]
            X_tgt = b_tgt.X[:, top]
            X_tgt_s = (X_tgt - mu) / sigma
            X_tgt_t = torch.as_tensor(X_tgt_s[:, None, :].astype(np.float32))
            y_tgt_z = b_tgt.y - 1
            # full target batch evaluation (no chronological split for QAT comparison)
            yhat_ptq = predict(model_ptq, X_tgt_t)
            yhat_qat = predict(model_qat, X_tgt_t)
            acc_ptq = EV.accuracy(y_tgt_z, yhat_ptq); f1_ptq = EV.macro_f1(y_tgt_z, yhat_ptq)
            acc_qat = EV.accuracy(y_tgt_z, yhat_qat); f1_qat = EV.macro_f1(y_tgt_z, yhat_qat)
            w.writerow([seed, bid, "PTQ", round(acc_ptq,4), round(f1_ptq,4), len(y_tgt_z), round(dt,1)])
            w.writerow([seed, bid, "QAT", round(acc_qat,4), round(f1_qat,4), len(y_tgt_z), round(dt,1)])
            fh.flush()
            print(f"  seed={seed} B{bid}: PTQ={acc_ptq:.4f}  QAT={acc_qat:.4f}  Δ={(acc_qat-acc_ptq)*100:+.2f}pp")
    fh.close()


if __name__ == "__main__":
    main()
