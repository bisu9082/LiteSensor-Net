"""T1: LiteSensor-Net advanced tuning — push to 95%+ accuracy.

Recipe:
  * 200 epochs (vs 100) + AdamW + cosine warmup (15 ep) + label smoothing 0.10
  * Mixup α=0.2 (1D-friendly via beta sample)
  * EMA model weights (decay 0.999)
  * Best-of-3 ensemble per seed (3 random inits, logit-averaging on test)
  * 5 seeds × 3 inits = 15 trainings
  * batch_size=16, lr_max=3e-3, wd=5e-4

Usage:
    python run_litesensor_t1.py --seeds 17
    python run_litesensor_t1.py --seeds 17,42,113,271,314 --inits 3
"""
import argparse, csv, copy, math, sys, time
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


def mixup_batch(x, y, alpha=0.2):
    """Mixup for 1D sensor input. Returns mixed_x, y_a, y_b, lam."""
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0))
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam


class EMAModel:
    """Exponential moving average of model parameters."""
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model):
        msd = model.state_dict()
        for k in self.shadow:
            if self.shadow[k].dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(msd[k].detach(), alpha=1 - self.decay)
            else:
                self.shadow[k] = msd[k].detach().clone()

    def apply_to(self, model):
        model.load_state_dict(self.shadow)


def cosine_warmup(ep, total, warmup, lr_max, lr_min=1e-5):
    if ep < warmup:
        return lr_max * (ep + 1) / warmup
    t = (ep - warmup) / (total - warmup)
    return lr_min + (lr_max - lr_min) * 0.5 * (1 + math.cos(math.pi * t))


def train_one_init(Xt, yt, Xv, yv, epochs=200, batch=16, lr_max=3e-3, wd=5e-4,
                   warmup=15, label_smooth=0.10, mixup_alpha=0.0, ema_decay=0.99):
    model = M.LiteSensorNet(in_ch=1, n_classes=6, widths=(32, 64, 64),
                            dropout=0.30, kernel=3, return_features=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=wd)
    ema = EMAModel(model, decay=ema_decay)
    n = Xt.size(0)
    best_val, best_state = 0.0, None
    for ep in range(epochs):
        lr = cosine_warmup(ep, epochs, warmup, lr_max)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            sel = perm[i:i + batch]
            xb, yb = Xt[sel], yt[sel]
            xb, ya, yb2, lam = mixup_batch(xb, yb, mixup_alpha)
            out = model(xb)
            if isinstance(out, tuple): out = out[0]
            loss = lam * F.cross_entropy(out, ya, label_smoothing=label_smooth) \
                 + (1 - lam) * F.cross_entropy(out, yb2, label_smoothing=label_smooth)
            opt.zero_grad(); loss.backward(); opt.step()
            ema.update(model)
        # Validate using model AND EMA, keep best
        model.eval()
        with torch.no_grad():
            out_v = model(Xv)
            if isinstance(out_v, tuple): out_v = out_v[0]
            v_acc_model = float((out_v.argmax(-1) == yv).float().mean())
        ema_model = copy.deepcopy(model)
        ema.apply_to(ema_model); ema_model.eval()
        with torch.no_grad():
            out_v = ema_model(Xv)
            if isinstance(out_v, tuple): out_v = out_v[0]
            v_acc_ema = float((out_v.argmax(-1) == yv).float().mean())
        v_acc = max(v_acc_model, v_acc_ema)
        src_state = model.state_dict() if v_acc_model >= v_acc_ema else ema_model.state_dict()
        if v_acc > best_val:
            best_val = v_acc
            best_state = {k: vv.detach().cpu().clone() for k, vv in src_state.items()}
    return best_state, best_val


def predict_logits(model, X, bs=256):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, X.size(0), bs):
            o = model(X[i:i + bs])
            if isinstance(o, tuple): o = o[0]
            outs.append(o.cpu())
    return torch.cat(outs, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17,42,113,271,314")
    ap.add_argument("--inits", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    raw_dir = ROOT / ".." / "raw" / "gas_drift" / "Dataset"
    b1 = DL.load_batch(str(raw_dir / "batch1.dat"), 1)
    top = DL.select_top_features(b1.X, b1.y, k=64, seed=42)
    X64 = b1.X[:, top]

    out_csv = ROOT / "results" / "raw_litesensor_t1.csv"
    write_header = not out_csv.exists()
    fh = out_csv.open("a", newline="")
    w = csv.DictWriter(fh, fieldnames=[
        "seed", "init", "test_acc_single", "best_val_acc",
        "ensemble_acc", "ensemble_f1", "train_s", "epochs"
    ])
    if write_header: w.writeheader()

    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        idx = np.random.permutation(len(b1.y))
        n_test = int(0.30 * len(b1.y))
        Xte, yte = X64[idx[:n_test]], b1.y[idx[:n_test]]
        Xtr, ytr = X64[idx[n_test:]], b1.y[idx[n_test:]]
        mu, sigma = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xtr_s = (Xtr - mu) / sigma; Xte_s = (Xte - mu) / sigma
        perm = np.random.permutation(len(ytr)); v = int(0.20 * len(perm))
        Xv = torch.as_tensor(Xtr_s[perm[:v], None, :].astype(np.float32))
        yv = torch.as_tensor(ytr[perm[:v]] - 1, dtype=torch.long)
        Xt = torch.as_tensor(Xtr_s[perm[v:], None, :].astype(np.float32))
        yt = torch.as_tensor(ytr[perm[v:]] - 1, dtype=torch.long)
        Xte_t = torch.as_tensor(Xte_s[:, None, :].astype(np.float32))
        yten = yte - 1

        # Best-of-3 ensemble per seed
        logit_avg = None
        single_accs = []
        for k in range(args.inits):
            torch.manual_seed(seed * 100 + k); np.random.seed(seed * 100 + k)
            t0 = time.time()
            best_state, best_v = train_one_init(Xt, yt, Xv, yv,
                                                 epochs=args.epochs, batch=args.bs)
            dt = time.time() - t0
            model = M.LiteSensorNet(in_ch=1, n_classes=6, widths=(32, 64, 64),
                                    dropout=0.30, kernel=3, return_features=True)
            model.load_state_dict(best_state)
            logits = predict_logits(model, Xte_t)
            yhat = logits.argmax(-1).numpy()
            acc_k = EV.accuracy(yten, yhat)
            single_accs.append(acc_k)
            if logit_avg is None: logit_avg = logits.clone()
            else: logit_avg += logits
            print(f"  seed={seed} init={k}  acc={acc_k:.4f}  val={best_v:.4f}  t={dt:.1f}s")
            w.writerow({"seed": seed, "init": k,
                        "test_acc_single": round(acc_k, 4),
                        "best_val_acc": round(best_v, 4),
                        "ensemble_acc": "", "ensemble_f1": "",
                        "train_s": round(dt, 1), "epochs": args.epochs})
            fh.flush()

        # Ensemble: logit-average
        yhat_ens = logit_avg.argmax(-1).numpy()
        acc_ens = EV.accuracy(yten, yhat_ens)
        f1_ens = EV.macro_f1(yten, yhat_ens)
        print(f"  ENSEMBLE seed={seed}: acc={acc_ens:.4f}  f1={f1_ens:.4f}  "
              f"(single mean {np.mean(single_accs):.4f}±{np.std(single_accs, ddof=1):.4f})")
        w.writerow({"seed": seed, "init": "ENSEMBLE",
                    "test_acc_single": "", "best_val_acc": "",
                    "ensemble_acc": round(acc_ens, 4),
                    "ensemble_f1": round(f1_ens, 4),
                    "train_s": "", "epochs": args.epochs})
        fh.flush()
    fh.close()


if __name__ == "__main__":
    main()
