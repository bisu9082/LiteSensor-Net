"""KD-DM v4 runner — grid search OR full evaluation.

Mode A (grid): test T × α × β on Batch 6 (representative size, all 6 classes present)
Mode B (full): use best hyperparam, run 9 batches × N seeds × all conditions

Usage:
    python run_kdm_v4.py --mode grid
    python run_kdm_v4.py --mode full --T 2.0 --alpha 0.7 --beta 0.5
    python run_kdm_v4.py --mode full --batch 7 --seeds 17,42 --T 2.0 --alpha 0.7 --beta 0.5
"""
from __future__ import annotations
import argparse, csv, json, math, sys, time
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
from modules import training as TR
from modules import kd_dm_v4 as KD4
from sklearn.ensemble import RandomForestClassifier


def standardise_train_test(X_tr, X_te):
    mu = X_tr.mean(0); sigma = X_tr.std(0) + 1e-8
    return (X_tr - mu) / sigma, (X_te - mu) / sigma, mu, sigma


def reshape16x8(X):
    return DL.reshape_for_sensors(X, n_sensors=16, n_feat_per_sensor=8)


def get_teacher(b1, seed, epochs=50, device="cpu"):
    """Train LiteSensor teacher on Batch 1 (16,8) input."""
    torch.manual_seed(seed); np.random.seed(seed)
    n_test = int(0.30 * len(b1.y))
    Xtr_full = b1.X[:len(b1.y)-n_test]
    mu = Xtr_full.mean(0); sigma = Xtr_full.std(0) + 1e-8
    Xb_n = (b1.X - mu) / sigma  # apply to all 445
    # 80:20 val split inside train portion
    idx = np.arange(len(b1.y) - n_test)
    np.random.shuffle(idx)
    v = int(0.20 * len(idx))
    Xtr = reshape16x8(Xb_n[idx[v:]]); ytr = b1.y[idx[v:]] - 1
    Xv  = reshape16x8(Xb_n[idx[:v]]); yv  = b1.y[idx[:v]] - 1
    teacher = M.LiteSensorNet(in_ch=16, n_classes=6, widths=(32,64,64), dropout=0.30, kernel=3, return_features=True)
    res = TR.train_supervised(teacher, Xtr, ytr, Xv, yv,
                              epochs=epochs, lr=3e-3, batch_size=32, device=device)
    teacher.load_state_dict(res.best_state)
    return teacher, mu, sigma


def evaluate_drift(teacher, b_target, mu_src, sigma_src, frac, seed, device,
                   T, alpha, beta, epochs_schedule, mode_v4=True):
    """One (batch, seed, condition) measurement. Returns dict."""
    X_b = (b_target.X - mu_src) / sigma_src
    bd = DL.BatchData(b_target.batch_id, X_b, b_target.y, b_target.order)
    il, iu, ite = DL.stratified_chronological_split(
        bd, target_labeled_fraction=frac, test_holdout_fraction=0.30,
        rng=np.random.default_rng(seed + int(frac*100)),
    )
    if len(il) == 0 and frac > 0:
        return None
    Xl = reshape16x8(X_b[il]) if len(il) else np.zeros((0,16,8), dtype=np.float32)
    yl = torch.as_tensor(b_target.y[il] - 1, dtype=torch.long) if len(il) else torch.zeros(0, dtype=torch.long)
    Xu = reshape16x8(X_b[iu]) if len(iu) else np.zeros((0,16,8), dtype=np.float32)
    Xte = reshape16x8(X_b[ite]); yte = b_target.y[ite] - 1

    student = M.LiteSensorNet(in_ch=16, n_classes=6, widths=(32,64,64), dropout=0.30, kernel=3, return_features=True)
    student.load_state_dict(teacher.state_dict())

    if mode_v4:
        student, hist = KD4.fine_tune_kd_dm_v4(
            teacher, student,
            torch.as_tensor(Xl, dtype=torch.float32),
            yl,
            torch.as_tensor(Xu, dtype=torch.float32),
            epochs_schedule=epochs_schedule, alpha=alpha, beta=beta, T=T,
            lr_max=2e-3, batch_size=32, device=device,
            pseudo_label_threshold=0.7 if frac == 0 else 0.0,
        )
    else:
        # v3 baseline path — re-use kd_dm
        from modules import kd_dm as KD3
        student, _ = KD3.fine_tune_kd_dm(
            teacher, student,
            torch.as_tensor(Xl, dtype=torch.float32),
            yl,
            torch.as_tensor(Xu, dtype=torch.float32),
            epochs=sum(epochs_schedule), alpha=alpha, T=T,
            lr=2e-3, device=device, batch_size=32,
            pseudo_label_threshold=0.7 if frac == 0 else 0.0,
        )
        hist = None

    yhat = TR.predict(student, reshape16x8(X_b[ite]), device=device)
    acc = EV.accuracy(yte, yhat)
    f1 = EV.macro_f1(yte, yhat)
    # Feature distance (penultimate) on test set
    with torch.no_grad():
        Xte_t = torch.as_tensor(Xte, dtype=torch.float32)
        t_out = teacher(Xte_t)
        s_out = student(Xte_t)
        t_feat = (t_out[1] if isinstance(t_out, tuple) else t_out).cpu().numpy()
        s_feat = (s_out[1] if isinstance(s_out, tuple) else s_out).cpu().numpy()
    feat_dist = float(np.mean((t_feat - s_feat) ** 2))
    return {"acc": acc, "f1": f1, "feat_dist": feat_dist, "n_test": len(yte), "history": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["grid", "full"], default="grid")
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=None,
                    help="full mode: single target batch (e.g., 2..10)")
    ap.add_argument("--seeds", default="17,42")
    ap.add_argument("--epochs_teacher", type=int, default=50)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    raw_dir = ROOT / ".." / "raw" / "gas_drift" / "Dataset"
    batches = DL.load_all_batches(str(raw_dir), n_batches=10)
    seeds = [int(s) for s in args.seeds.split(",")]
    out_dir = ROOT / "results" / "v4_kd_full"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "grid":
        grid_csv = out_dir / "T_alpha_beta_grid.csv"
        fh = grid_csv.open("a", newline="")
        w = csv.DictWriter(fh, fieldnames=["T", "alpha", "beta", "seed", "target_batch",
                                            "acc", "f1", "feat_dist", "n_test", "t_train_s"])
        if grid_csv.stat().st_size == 0: w.writeheader()
        target_batch_id = 6
        epochs_schedule = (10, 15, 15)
        for T in [1.5, 2.0, 3.0]:
            for alpha in [0.5, 0.7, 0.9]:
                for beta in [0.0, 0.5, 1.0]:
                    for seed in seeds:
                        teacher, mu, sigma = get_teacher(batches[0], seed, epochs=args.epochs_teacher, device=args.device)
                        t0 = time.time()
                        r = evaluate_drift(teacher, batches[target_batch_id-1], mu, sigma, 0.20, seed, args.device,
                                            T=T, alpha=alpha, beta=beta, epochs_schedule=epochs_schedule)
                        dt = time.time() - t0
                        if r:
                            row = {"T": T, "alpha": alpha, "beta": beta, "seed": seed,
                                   "target_batch": target_batch_id, "acc": round(r["acc"], 4),
                                   "f1": round(r["f1"], 4), "feat_dist": round(r["feat_dist"], 6),
                                   "n_test": r["n_test"], "t_train_s": round(dt, 1)}
                            w.writerow(row); fh.flush()
                            print(f"  T={T} α={alpha} β={beta} seed={seed} → acc={r['acc']:.4f} feat={r['feat_dist']:.4f} t={dt:.1f}s")
        fh.close()
    else:
        # full mode — single (batch, seeds, all conditions)
        full_csv = out_dir / "raw_results_v4.csv"
        feat_csv = out_dir / "feature_distance_v4.csv"
        fhf = full_csv.open("a", newline="")
        fhd = feat_csv.open("a", newline="")
        wf = csv.DictWriter(fhf, fieldnames=["seed", "target_batch", "method", "variant",
                                              "acc", "f1", "feat_dist", "n_test", "T", "alpha", "beta", "t_train_s"])
        wd = csv.DictWriter(fhd, fieldnames=["seed", "target_batch", "method", "feat_dist_mean", "feat_dist_std"])
        if full_csv.stat().st_size == 0: wf.writeheader()
        if feat_csv.stat().st_size == 0: wd.writeheader()
        batches_to_run = [args.batch] if args.batch else list(range(2, 11))
        for bid in batches_to_run:
            for seed in seeds:
                teacher, mu, sigma = get_teacher(batches[0], seed, epochs=args.epochs_teacher, device=args.device)
                # NC
                Xb_t = reshape16x8((batches[bid-1].X - mu) / sigma)
                bd = DL.BatchData(bid, (batches[bid-1].X - mu)/sigma, batches[bid-1].y, batches[bid-1].order)
                il, iu, ite = DL.stratified_chronological_split(bd, 0.20, 0.30, np.random.default_rng(seed))
                Xte_nc = reshape16x8(((batches[bid-1].X - mu)/sigma)[ite])
                yhat_nc = TR.predict(teacher, Xte_nc, device=args.device)
                yte_nc = batches[bid-1].y[ite] - 1
                wf.writerow({"seed": seed, "target_batch": bid, "method": "NC", "variant": "no_KD",
                             "acc": round(EV.accuracy(yte_nc, yhat_nc), 4),
                             "f1": round(EV.macro_f1(yte_nc, yhat_nc), 4),
                             "feat_dist": "", "n_test": len(yte_nc),
                             "T": "", "alpha": "", "beta": "", "t_train_s": ""}); fhf.flush()

                # KD-DM v4 with various labeled fractions
                epochs_schedule = (10, 15, 15)
                for frac in [0.05, 0.10, 0.20]:
                    t0 = time.time()
                    r = evaluate_drift(teacher, batches[bid-1], mu, sigma, frac, seed, args.device,
                                        T=args.T, alpha=args.alpha, beta=args.beta, epochs_schedule=epochs_schedule)
                    if r:
                        dt = time.time() - t0
                        wf.writerow({"seed": seed, "target_batch": bid,
                                     "method": f"KD-DM-v4-{int(frac*100):02d}",
                                     "variant": f"feat_β={args.beta}",
                                     "acc": round(r["acc"], 4), "f1": round(r["f1"], 4),
                                     "feat_dist": round(r["feat_dist"], 6), "n_test": r["n_test"],
                                     "T": args.T, "alpha": args.alpha, "beta": args.beta,
                                     "t_train_s": round(dt, 1)}); fhf.flush()
                        print(f"  b{bid} seed={seed} KD-DM-v4-{int(frac*100):02d}: acc={r['acc']:.4f} feat={r['feat_dist']:.4f} ({dt:.1f}s)")
                # KD-DM-unsup v4
                t0 = time.time()
                r_uns = evaluate_drift(teacher, batches[bid-1], mu, sigma, 0.0, seed, args.device,
                                        T=args.T, alpha=0.0, beta=args.beta, epochs_schedule=epochs_schedule)
                if r_uns:
                    dt = time.time() - t0
                    wf.writerow({"seed": seed, "target_batch": bid,
                                 "method": "KD-DM-v4-unsup", "variant": f"τ=0.7,feat_β={args.beta}",
                                 "acc": round(r_uns["acc"], 4), "f1": round(r_uns["f1"], 4),
                                 "feat_dist": round(r_uns["feat_dist"], 6), "n_test": r_uns["n_test"],
                                 "T": args.T, "alpha": 0.0, "beta": args.beta,
                                 "t_train_s": round(dt, 1)}); fhf.flush()
                # DRCA-fair-20 (reuse v3 code path)
                from modules import kd_dm as KD3
                Xs = reshape16x8((batches[0].X[:len(batches[0].y) - int(0.30*len(batches[0].y))] - mu) / sigma)
                ys = batches[0].y[:len(batches[0].y) - int(0.30*len(batches[0].y))] - 1
                bd2 = DL.BatchData(bid, (batches[bid-1].X - mu)/sigma, batches[bid-1].y, batches[bid-1].order)
                il2, iu2, ite2 = DL.stratified_chronological_split(bd2, 0.20, 0.30, np.random.default_rng(seed + 555))
                if len(il2):
                    Xl2 = reshape16x8(((batches[bid-1].X - mu)/sigma)[il2])
                    Xu2 = reshape16x8(((batches[bid-1].X - mu)/sigma)[iu2]) if len(iu2) else np.zeros((0,16,8), dtype=np.float32)
                    clf, _ = KD3.drca_fair_adapt(
                        lambda: RandomForestClassifier(n_estimators=80, random_state=seed),
                        teacher, Xs, ys, Xl2, batches[bid-1].y[il2] - 1, Xu2, device=args.device)
                    with torch.no_grad():
                        Ft_test = teacher(torch.as_tensor(reshape16x8(((batches[bid-1].X - mu)/sigma)[ite2]),
                                                          dtype=torch.float32, device=args.device))
                        Ft_test = (Ft_test[1] if isinstance(Ft_test, tuple) else Ft_test).cpu().numpy()
                    yhat_dr = clf.predict(Ft_test)
                    yte_dr = batches[bid-1].y[ite2] - 1
                    wf.writerow({"seed": seed, "target_batch": bid,
                                 "method": "DRCA-fair-20", "variant": "RF80",
                                 "acc": round(EV.accuracy(yte_dr, yhat_dr), 4),
                                 "f1": round(EV.macro_f1(yte_dr, yhat_dr), 4),
                                 "feat_dist": "", "n_test": len(yte_dr),
                                 "T": "", "alpha": "", "beta": "", "t_train_s": ""}); fhf.flush()
        fhf.close(); fhd.close()


if __name__ == "__main__":
    main()
