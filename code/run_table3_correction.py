"""Table 3 correction run — 5 models × 5 seeds × 100 epochs.

AdamW + cosine warmup + label smoothing + batch_size 16.
Single-chunk: each model × all 5 seeds in one bash call (<45s budget).

Usage:
    python run_table3_correction.py --model litesensor
    python run_table3_correction.py --model resnet1d
    ...
"""
import argparse, csv, json, math, time, sys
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
from modules import compression as C

SEEDS = [17, 42, 113, 271, 314]
EPOCHS = 100
BATCH_DEFAULT = 16
WARMUP = 10
LR_MAX = 3e-3
WD = 5e-4
LABEL_SMOOTH = 0.05


def get_lr(ep):
    if ep < WARMUP:
        return LR_MAX * (ep + 1) / WARMUP
    t = (ep - WARMUP) / (EPOCHS - WARMUP)
    return LR_MAX * 0.5 * (1 + math.cos(math.pi * t))


def train_one(model, Xt, yt, Xv, yv, epochs=EPOCHS, bs=BATCH_DEFAULT):
    opt = torch.optim.AdamW(model.parameters(), lr=LR_MAX, weight_decay=WD)
    n = Xt.size(0)
    best_v, best_state = 0.0, None
    history = []
    for ep in range(epochs):
        lr = get_lr(ep)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            sel = perm[i:i+bs]
            out = model(Xt[sel])
            if isinstance(out, tuple): out = out[0]
            loss = F.cross_entropy(out, yt[sel], label_smoothing=LABEL_SMOOTH)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out_v = model(Xv)
            if isinstance(out_v, tuple): out_v = out_v[0]
            v_acc = float((out_v.argmax(-1) == yv).float().mean())
        history.append({"epoch": ep, "lr": lr, "val_acc": v_acc})
        if v_acc > best_v:
            best_v = v_acc
            best_state = {k: vv.detach().cpu().clone() for k, vv in model.state_dict().items()}
    return best_state, best_v, history


def predict(model, X, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, X.size(0), bs):
            o = model(X[i:i+bs])
            if isinstance(o, tuple): o = o[0]
            out.append(o.argmax(-1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--model", required=True,
                    choices=["litesensor", "resnet1d", "mobilenet1d", "inceptiontime1d"])
    ap.add_argument("--seeds", default=None, help="comma-separated subset of seeds")
    args = ap.parse_args()
    use_seeds = SEEDS if not args.seeds else [int(s) for s in args.seeds.split(",")]

    raw_dir = ROOT / ".." / "raw" / "gas_drift" / "Dataset"
    b1 = DL.load_batch(str(raw_dir / "batch1.dat"), 1)
    top = DL.select_top_features(b1.X, b1.y, k=64, seed=42)
    X64 = b1.X[:, top]

    out_csv = ROOT / "results" / "raw_table3_correction.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists()
    fh = out_csv.open("a", newline="")
    w = csv.DictWriter(fh, fieldnames=[
        "model", "seed", "test_acc", "macro_f1", "best_val_acc",
        "params", "size_fp32_kB", "size_int8_kB", "infer_ms", "train_s"
    ])
    if write_header:
        w.writeheader()

    for seed in use_seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        idx = np.random.permutation(len(b1.y))
        n_test = int(0.30 * len(b1.y))
        Xte, yte = X64[idx[:n_test]], b1.y[idx[:n_test]]
        Xtr, ytr = X64[idx[n_test:]], b1.y[idx[n_test:]]
        mu = Xtr.mean(0); sigma = Xtr.std(0) + 1e-8
        Xtr_s = (Xtr - mu) / sigma; Xte_s = (Xte - mu) / sigma
        perm = np.random.permutation(len(ytr)); v = int(0.20 * len(perm))
        Xv  = Xtr_s[perm[:v], None, :].astype(np.float32); yv  = ytr[perm[:v]] - 1
        Xt  = Xtr_s[perm[v:], None, :].astype(np.float32); yt  = ytr[perm[v:]] - 1
        Xte_n = Xte_s[:, None, :].astype(np.float32);       yten = yte - 1

        # All models accept (N, 1, 64) — in_ch=1, length=64
        if args.model == "litesensor":
            model = M.LiteSensorNet(in_ch=1, n_classes=6, widths=(32,64,64), dropout=0.30, kernel=3, return_features=True)
        elif args.model == "resnet1d":
            model = M.ResNet1D(in_ch=1, n_classes=6, blocks=(2,2,2), base=32)
        elif args.model == "mobilenet1d":
            model = M.MobileNet1D(in_ch=1, n_classes=6, w=0.5, expand=4)
        elif args.model == "inceptiontime1d":
            model = M.InceptionTime1D(in_ch=1, n_classes=6, n_modules=3, n_filters=16, bottleneck=8)

        n_params = M.count_parameters(model)
        Xt_t = torch.as_tensor(Xt); yt_t = torch.as_tensor(yt, dtype=torch.long)
        Xv_t = torch.as_tensor(Xv); yv_t = torch.as_tensor(yv, dtype=torch.long)
        Xte_t = torch.as_tensor(Xte_n)

        t0 = time.time()
        best_state, best_v, _ = train_one(model, Xt_t, yt_t, Xv_t, yv_t, bs=args.bs)
        dt = time.time() - t0
        model.load_state_dict(best_state)
        yhat = predict(model, Xte_t)
        t1 = time.time()
        for _ in range(3):
            _ = predict(model, Xte_t[:1])
        inf_ms = (time.time() - t1) / 3 * 1000

        acc = EV.accuracy(yten, yhat)
        f1 = EV.macro_f1(yten, yhat)
        row = {
            "model": args.model, "seed": seed,
            "test_acc": round(acc, 4), "macro_f1": round(f1, 4),
            "best_val_acc": round(best_v, 4),
            "params": n_params,
            "size_fp32_kB": round(n_params * 4 / 1024, 2),
            "size_int8_kB": round(n_params / 1024, 2),
            "infer_ms": round(inf_ms, 2),
            "train_s": round(dt, 1),
        }
        w.writerow(row); fh.flush()
        print(f"  {args.model:18s} seed={seed:>3d}  acc={acc:.4f}  f1={f1:.4f}  val={best_v:.4f}  params={n_params:>7,}  inf={inf_ms:.2f}ms  train={dt:.1f}s")
    fh.close()


if __name__ == "__main__":
    main()
