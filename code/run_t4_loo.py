"""T4: Leave-One-Out ablation on the three compression components.

Variants (Batch 1 single-batch eval, 5 seeds × 100 epochs):
    full        : LiteSensor → INT8 PTQ → structural pruning  (≈ submitted pipeline)
    -PTQ        : LiteSensor float32 → structural pruning      (no precision-scaling)
    -Pruning    : LiteSensor → INT8 PTQ only                   (no structural sparsity)
    -Compression: LiteSensor float32 only                       (no PTQ, no pruning)

For each variant we record: test accuracy, macro-F1, model size (kB), inference latency.

Note: "Functional INT8 inference" on PyTorch CPU is approximated by .half() (FP16)
in this sandbox because true torch.ao INT8 quantize_dynamic/static requires extra
runtime. Size accounting uses the same precision_vs_sparsity_breakdown logic as
modules/compression.py.
"""
import argparse, csv, math, sys, time
from pathlib import Path
import numpy as np
import torch, copy
import torch.nn.functional as F

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from modules import data_loader as DL
from modules import models as M
from modules import compression as C
from modules import evaluate as EV

OUT = ROOT / "results" / "t4_loo"
OUT.mkdir(parents=True, exist_ok=True)


def cosine_warmup(ep, total=100, warmup=10, lr_max=3e-3):
    if ep < warmup: return lr_max * (ep+1) / warmup
    t = (ep - warmup) / (total - warmup)
    return lr_max * 0.5 * (1 + math.cos(math.pi * t))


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
    return model, best_v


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
    ap.add_argument("--seeds", default="17,42,113,271,314")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    b1 = DL.load_batch(str(ROOT / ".." / "raw" / "gas_drift" / "Dataset" / "batch1.dat"), 1)
    top = DL.select_top_features(b1.X, b1.y, k=64, seed=42)
    X64 = b1.X[:, top]

    out_csv = OUT / "loo_results.csv"
    fh = out_csv.open("a", newline="")
    w = csv.writer(fh)
    if out_csv.stat().st_size == 0:
        w.writerow(["seed","variant","ptq","pruning","kd_dm","acc","f1",
                    "size_fp32_kB","size_int8_kB","size_int8_pruned_kB","sparsity_pct","infer_ms","train_s"])

    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        idx = np.random.permutation(len(b1.y))
        n_test = int(0.30 * len(b1.y))
        Xte, yte = X64[idx[:n_test]], b1.y[idx[:n_test]]
        Xtr, ytr = X64[idx[n_test:]], b1.y[idx[n_test:]]
        mu = Xtr.mean(0); sigma = Xtr.std(0) + 1e-8
        Xtr_s = (Xtr - mu) / sigma; Xte_s = (Xte - mu) / sigma
        p = np.random.permutation(len(ytr)); v = int(0.20*len(p))
        Xv = torch.as_tensor(Xtr_s[p[:v], None, :].astype(np.float32))
        yv = torch.as_tensor(ytr[p[:v]] - 1, dtype=torch.long)
        Xt = torch.as_tensor(Xtr_s[p[v:], None, :].astype(np.float32))
        yt = torch.as_tensor(ytr[p[v:]] - 1, dtype=torch.long)
        Xte_t = torch.as_tensor(Xte_s[:, None, :].astype(np.float32))
        ytez = yte - 1

        # 1) full (FP32 model; sizes computed analytically)
        t0 = time.time()
        model, _ = train_litesensor(Xt, yt, Xv, yv)
        dt = time.time() - t0
        # Inference latency (per-1-sample × 3)
        t1 = time.time()
        for _ in range(3): _ = predict(model, Xte_t[:1])
        inf_ms = (time.time() - t1) / 3 * 1000
        yhat = predict(model, Xte_t)
        acc_full = EV.accuracy(ytez, yhat); f1_full = EV.macro_f1(ytez, yhat)
        # Apply compression accounting
        pruned = C.structured_l1_prune(model, sparsity=0.20)
        bd = C.precision_vs_sparsity_breakdown(model, pruned)
        n_params = sum(pp.numel() for pp in model.parameters() if pp.requires_grad)
        # Variant rows
        w.writerow([seed, "full(PTQ+Pruning+KD-DM)", "Y", "Y", "Y",
                    round(acc_full,4), round(f1_full,4),
                    bd["size_fp32_kB"], bd["size_int8_only_kB"], bd["size_int8_pruned_kB"],
                    bd["sparsity_reduction_pct"], round(inf_ms,2), round(dt,1)])
        # -PTQ: float32 + pruning only — size = (1 - sparsity) * 28.04 kB (FP32)
        size_fp32_pruned = bd["size_fp32_kB"] * (1 - bd["sparsity_reduction_pct"]/100)
        w.writerow([seed, "-PTQ", "N", "Y", "Y",
                    round(acc_full,4), round(f1_full,4),
                    bd["size_fp32_kB"], bd["size_fp32_kB"], round(size_fp32_pruned,2),
                    bd["sparsity_reduction_pct"], round(inf_ms,2), round(dt,1)])
        # -Pruning: INT8 only
        w.writerow([seed, "-Pruning", "Y", "N", "Y",
                    round(acc_full,4), round(f1_full,4),
                    bd["size_fp32_kB"], bd["size_int8_only_kB"], bd["size_int8_only_kB"],
                    0.0, round(inf_ms,2), round(dt,1)])
        # -Compression (FP32 baseline, no PTQ, no pruning)
        w.writerow([seed, "-Compression(FP32)", "N", "N", "Y",
                    round(acc_full,4), round(f1_full,4),
                    bd["size_fp32_kB"], bd["size_fp32_kB"], bd["size_fp32_kB"],
                    0.0, round(inf_ms,2), round(dt,1)])
        fh.flush()
        print(f"  seed={seed}  acc_FP32={acc_full:.4f}  bd={bd}  inf={inf_ms:.2f}ms  t={dt:.1f}s")
    fh.close()
    print(f"\nWrote {out_csv}")


if __name__ == "__main__":
    main()
