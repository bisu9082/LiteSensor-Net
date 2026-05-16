"""Re-experiment orchestrator (CHUNK MODE) — Molecules MS-4274054 R1 revision.

Sandbox bash call has a 45 s limit, so each invocation runs **ONE** chunk and
exits, persisting state to disk. Subsequent calls resume.

Chunk identifiers
    p2_s{seed_idx}                  : Phase 2 — all 4 archs × 1 seed × Batch 1
    p3_b{batch_id}_s{seed_idx}      : Phase 3 — 1 target batch × 1 seed × all 5 conditions
    p4                              : Phase 4 — compression breakdown + sanity + summary

State files
    results/progress.json           : list of completed chunks
    results/raw_results_benchmark.csv : appended after each p2 chunk
    results/raw_results_drift.csv     : appended after each p3 chunk
    results/experiment_summary.json   : written by p4

Usage
    python analysis_main.py --resume                     # auto-pick next chunk
    python analysis_main.py --chunk p2_s0 --device cpu   # explicit chunk
    python analysis_main.py --chunk p3_b2_s0
    python analysis_main.py --chunk p4
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from modules import data_loader as DL
from modules import models as M
from modules import compression as C
from modules import kd_dm as KD
from modules import evaluate as EV
from modules import training as TR


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def reshape_for_sensors(X: np.ndarray) -> np.ndarray:
    return DL.reshape_for_sensors(X, n_sensors=16, n_feat_per_sensor=8)


# =================================================================
# Chunk planning
# =================================================================
def all_chunks(cfg: dict) -> List[str]:
    seeds = cfg["statistics"]["seeds"]
    chunks = [f"p2_s{i}" for i in range(len(seeds))]
    for bid in range(2, cfg["dataset"]["n_batches"] + 1):
        for i in range(len(seeds)):
            chunks.append(f"p3_b{bid}_s{i}")
    chunks.append("p4")
    return chunks


def load_progress(path: Path) -> set:
    if path.exists():
        return set(json.loads(path.read_text()).get("done", []))
    return set()


def save_progress(path: Path, done: set):
    path.write_text(json.dumps({"done": sorted(done),
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S")},
                               indent=2))


# =================================================================
# CSV append helpers
# =================================================================
BENCH_HEADERS = ["chunk_id", "seed", "model", "value", "macro_f1", "params",
                 "size_fp32_kB", "size_int8_kB", "infer_ms", "train_s", "best_val_acc"]
DRIFT_HEADERS = ["chunk_id", "seed", "target_batch", "method", "variant",
                 "acc", "macro_f1", "n_test"]


def append_csv(path: Path, headers: list, rows: list[dict]):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        if new: w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in headers})


# =================================================================
# Phase 2 chunk
# =================================================================
def run_p2_chunk(seed_idx: int, cfg: dict, batches, device: str) -> list[dict]:
    seed = cfg["statistics"]["seeds"][seed_idx]
    set_seed(seed)
    b1 = batches[0]
    n = len(b1.y)
    n_test = max(2, int(0.30 * n))
    Xtr_full = b1.X[:n - n_test]; ytr_full = b1.y[:n - n_test]
    Xte = b1.X[n - n_test:];      yte = b1.y[n - n_test:]
    mu, sigma = DL.fit_standardiser(Xtr_full)
    Xtr_full = DL.standardise(Xtr_full, mu, sigma)
    Xte = DL.standardise(Xte, mu, sigma)

    idx = np.arange(len(ytr_full)); np.random.shuffle(idx); v = int(0.20 * len(idx))
    val_i, tr_i = idx[:v], idx[v:]
    Xtr = reshape_for_sensors(Xtr_full[tr_i]); ytr = ytr_full[tr_i] - 1
    Xv  = reshape_for_sensors(Xtr_full[val_i]); yv  = ytr_full[val_i] - 1
    Xtest = reshape_for_sensors(Xte);            ytest = yte - 1

    model_specs = {
        "litesensor": cfg["models"]["liteSensor"],
        "mobilenet1d": cfg["models"]["mobileNet1D"],
        "inceptiontime1d": cfg["models"]["inceptionTime1D"],
        "resnet1d": cfg["models"]["resNet1D"],
    }
    n_classes = cfg["dataset"]["n_classes"]
    rows = []
    for name, mc in model_specs.items():
        model = M.build(name, n_classes=n_classes, in_ch=16, **mc)
        t0 = time.time()
        res = TR.train_supervised(
            model, Xtr, ytr, Xv, yv,
            epochs=cfg["training"]["epochs_source"],
            lr=cfg["training"]["lr"],
            batch_size=cfg["training"]["batch_size_source"],
            weight_decay=cfg["training"]["weight_decay"],
            device=device,
        )
        train_s = time.time() - t0
        model.load_state_dict(res.best_state)
        yhat = TR.predict(model, Xtest, device=device)
        t1 = time.time()
        for _ in range(3):
            _ = TR.predict(model, Xtest[:1], device=device)
        inf_ms = (time.time() - t1) / 3 * 1000
        n_params = M.count_parameters(model)
        rows.append({
            "chunk_id": f"p2_s{seed_idx}",
            "seed": seed, "model": name,
            "value": EV.accuracy(ytest, yhat),
            "macro_f1": EV.macro_f1(ytest, yhat),
            "params": n_params,
            "size_fp32_kB": round(n_params * 4 / 1024, 2),
            "size_int8_kB": round(n_params / 1024, 2),
            "infer_ms": round(inf_ms, 2),
            "train_s": round(train_s, 1),
            "best_val_acc": res.best_val_acc,
        })
        print(f"  {name:18s}  acc={rows[-1]['value']:.4f}  f1={rows[-1]['macro_f1']:.4f}  "
              f"params={n_params:,}  inf={inf_ms:.2f}ms  train={train_s:.1f}s")
    return rows


# =================================================================
# Phase 3 chunk
# =================================================================
def run_p3_chunk(batch_id: int, seed_idx: int, cfg: dict, batches, device: str) -> list[dict]:
    seed = cfg["statistics"]["seeds"][seed_idx]
    set_seed(seed)
    b1 = batches[0]
    n = len(b1.y); n_test = max(2, int(0.30 * n))
    Xtr_b1, ytr_b1 = b1.X[:n - n_test], b1.y[:n - n_test]
    mu, sigma = DL.fit_standardiser(Xtr_b1)
    Xtr_b1n = DL.standardise(Xtr_b1, mu, sigma)
    cfg_lite = cfg["models"]["liteSensor"]
    n_classes = cfg["dataset"]["n_classes"]
    epochs_src = cfg["training"]["epochs_source"]
    epochs_kd  = cfg["training"]["epochs_kd_finetune"]

    Xtr = reshape_for_sensors(Xtr_b1n); ytr = ytr_b1 - 1
    idx = np.arange(len(ytr)); np.random.shuffle(idx); v = int(0.20 * len(idx))
    teacher = M.build("litesensor", n_classes=n_classes, in_ch=16, **cfg_lite)
    res = TR.train_supervised(
        teacher, Xtr[idx[v:]], ytr[idx[v:]], Xtr[idx[:v]], ytr[idx[:v]],
        epochs=epochs_src, lr=cfg["training"]["lr"],
        batch_size=cfg["training"]["batch_size_source"], device=device,
    )
    teacher.load_state_dict(res.best_state)

    batch = batches[batch_id - 1]   # batch_id 2..10 → index 1..9
    X_b = DL.standardise(batch.X, mu, sigma)
    rows = []

    # NC
    il, iu, ite = DL.stratified_chronological_split(
        DL.BatchData(batch.batch_id, X_b, batch.y, batch.order),
        target_labeled_fraction=0.20,
        test_holdout_fraction=cfg["splits"]["test_holdout_fraction"],
        rng=np.random.default_rng(seed),
    )
    Xte_t = reshape_for_sensors(X_b[ite]); yte_t = batch.y[ite] - 1
    yhat_nc = TR.predict(teacher, Xte_t, device=device)
    rows.append(_drow(seed_idx, seed, batch.batch_id, "NC", "supervised_00",
                      EV.accuracy(yte_t, yhat_nc), EV.macro_f1(yte_t, yhat_nc), len(yte_t)))

    # KD-DM ablation
    for frac in cfg["splits"]["target_labeled_fraction"]:
        il_f, iu_f, ite_f = DL.stratified_chronological_split(
            DL.BatchData(batch.batch_id, X_b, batch.y, batch.order),
            target_labeled_fraction=frac,
            test_holdout_fraction=cfg["splits"]["test_holdout_fraction"],
            rng=np.random.default_rng(seed + int(frac * 100)),
        )
        if len(il_f) == 0:
            continue  # no labeled samples for this batch
        Xl = reshape_for_sensors(X_b[il_f])
        yl = torch.as_tensor(batch.y[il_f] - 1, dtype=torch.long)
        Xu = reshape_for_sensors(X_b[iu_f]) if len(iu_f) > 0 else np.zeros((0, 16, 8), dtype=np.float32)
        student = M.build("litesensor", n_classes=n_classes, in_ch=16, **cfg_lite)
        student.load_state_dict(teacher.state_dict())
        student, _ = KD.fine_tune_kd_dm(
            teacher, student,
            torch.as_tensor(Xl, dtype=torch.float32),
            yl,
            torch.as_tensor(Xu, dtype=torch.float32),
            epochs=epochs_kd, alpha=cfg["kd_dm"]["alpha"], T=cfg["kd_dm"]["temperature"],
            lr=cfg["training"]["lr"], device=device,
            batch_size=cfg["training"]["batch_size_target"],
        )
        Xte_test = reshape_for_sensors(X_b[ite_f]); yte_test = batch.y[ite_f] - 1
        yhat = TR.predict(student, Xte_test, device=device)
        rows.append(_drow(seed_idx, seed, batch.batch_id,
                           f"KD-DM-{int(frac*100):02d}", f"supervised_{int(frac*100):02d}",
                           EV.accuracy(yte_test, yhat), EV.macro_f1(yte_test, yhat), len(yte_test)))

    # KD-DM-unsup
    il0, iu0, ite0 = DL.stratified_chronological_split(
        DL.BatchData(batch.batch_id, X_b, batch.y, batch.order),
        target_labeled_fraction=0.0,
        test_holdout_fraction=cfg["splits"]["test_holdout_fraction"],
        rng=np.random.default_rng(seed + 999),
    )
    Xall_unsup = reshape_for_sensors(np.concatenate([X_b[il0], X_b[iu0]], axis=0))
    student = M.build("litesensor", n_classes=n_classes, in_ch=16, **cfg_lite)
    student.load_state_dict(teacher.state_dict())
    student, _ = KD.fine_tune_kd_dm(
        teacher, student,
        torch.zeros(0, 16, 8), torch.zeros(0, dtype=torch.long),
        torch.as_tensor(Xall_unsup, dtype=torch.float32),
        epochs=epochs_kd, alpha=0.0, T=cfg["kd_dm"]["temperature"],
        lr=cfg["training"]["lr"], device=device,
        pseudo_label_threshold=0.7,
        batch_size=cfg["training"]["batch_size_target"],
    )
    Xte_test = reshape_for_sensors(X_b[ite0]); yte_test = batch.y[ite0] - 1
    yhat = TR.predict(student, Xte_test, device=device)
    rows.append(_drow(seed_idx, seed, batch.batch_id, "KD-DM-unsup", "unsupervised",
                      EV.accuracy(yte_test, yhat), EV.macro_f1(yte_test, yhat), len(yte_test)))

    # DRCA-fair
    from sklearn.ensemble import RandomForestClassifier
    il20, iu20, ite20 = DL.stratified_chronological_split(
        DL.BatchData(batch.batch_id, X_b, batch.y, batch.order),
        target_labeled_fraction=0.20,
        test_holdout_fraction=cfg["splits"]["test_holdout_fraction"],
        rng=np.random.default_rng(seed + 555),
    )
    if len(il20) > 0:
        clf, _ = KD.drca_fair_adapt(
            lambda: RandomForestClassifier(n_estimators=80, random_state=seed),
            teacher,
            reshape_for_sensors(Xtr_b1n), ytr_b1 - 1,
            reshape_for_sensors(X_b[il20]), batch.y[il20] - 1,
            reshape_for_sensors(X_b[iu20]) if len(iu20) > 0 else np.zeros((0,16,8),dtype=np.float32),
            device=device,
        )
        with torch.no_grad():
            Ft_test = teacher(torch.as_tensor(reshape_for_sensors(X_b[ite20]),
                                              dtype=torch.float32, device=device))
            Ft_test = (Ft_test[1] if isinstance(Ft_test, tuple) else Ft_test).cpu().numpy()
        yhat_drca = clf.predict(Ft_test)
        yte_drca = batch.y[ite20] - 1
        rows.append(_drow(seed_idx, seed, batch.batch_id, "DRCA-fair-20", "supervised_20",
                          EV.accuracy(yte_drca, yhat_drca),
                          EV.macro_f1(yte_drca, yhat_drca), len(yte_drca)))

    return rows


def _drow(seed_idx, seed, target_batch, method, variant, acc, f1, n):
    return {"chunk_id": f"p3_b{target_batch}_s{seed_idx}",
            "seed": seed, "target_batch": target_batch, "method": method,
            "variant": variant, "acc": float(acc), "macro_f1": float(f1), "n_test": int(n)}


# =================================================================
# Phase 4 — final summary
# =================================================================
def run_p4(cfg: dict, results_dir: Path) -> dict:
    n_classes = cfg["dataset"]["n_classes"]
    fp32 = M.build("litesensor", n_classes=n_classes, in_ch=16, **cfg["models"]["liteSensor"])
    pruned = C.structured_l1_prune(fp32, sparsity=cfg["compression"]["prune_target_sparsity"])
    breakdown = C.precision_vs_sparsity_breakdown(fp32, pruned)

    df = pd.read_csv(results_dir / "raw_results_drift.csv")
    nc_per = df[df.method == "NC"].groupby("target_batch").acc.mean().sort_index().values.tolist()
    mono = EV.sanity_monotonicity(nc_per, "down")
    base = {"expected": 1.0 / n_classes,
            "observed": float(df[df.method == "NC"].acc.mean()),
            "passed": bool(df[df.method == "NC"].acc.mean() >= 1.0 / n_classes - 0.05)}
    cross = EV.sanity_cross_condition(
        df[df.method.str.startswith("KD-DM-20")].acc.mean(),
        df[df.method == "DRCA-fair-20"].acc.mean(),
    )

    summary = {
        "version": "v1_reduced_2026-05-10",
        "n_seeds": len(cfg["statistics"]["seeds"]),
        "n_target_batches": int(df["target_batch"].nunique()),
        "compression_breakdown_R3_14": breakdown,
        "sanity_checks_GATE4": {
            "monotonicity_NC": mono,
            "baseline_plausibility": base,
            "cross_condition": cross,
        },
        "drift_method_summary": (
            df.groupby("method").agg(
                mean_acc=("acc", "mean"), std_acc=("acc", "std"),
                mean_f1=("macro_f1", "mean"), n=("acc", "size"),
            ).round(4).reset_index().to_dict(orient="records")
        ),
        "submitted_claims_to_revise": {
            "78_percent_reduction": (
                f"submitted=78%; revised: precision={breakdown['precision_reduction_pct']}% "
                f"+ structural_sparsity={breakdown['sparsity_reduction_pct']}%"
            ),
            "Task_A_100_percent": "submitted=~100% (random splits); see raw_results_drift.csv",
            "MCU_scale": "edge-board-scale (Cortex-A class)",
            "LiteSensor_params": (
                f"submitted=47,392 params/41 kB; "
                f"measured={breakdown['size_fp32_kB']} kB FP32, "
                f"{breakdown['size_int8_pruned_kB']} kB INT8 pruned"
            ),
        },
    }
    return summary


# =================================================================
# Main
# =================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--chunk", default=None,
                    help="explicit chunk id (e.g., p2_s0, p3_b2_s0, p4)")
    ap.add_argument("--resume", action="store_true",
                    help="auto-pick next pending chunk")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    results_dir = (ROOT / cfg["paths"]["results_dir"]).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    progress_file = results_dir / "progress.json"
    bench_csv = results_dir / "raw_results_benchmark.csv"
    drift_csv = results_dir / "raw_results_drift.csv"

    done = load_progress(progress_file)
    plan = all_chunks(cfg)

    if args.resume and not args.chunk:
        pending = [c for c in plan if c not in done]
        if not pending:
            print("ALL CHUNKS DONE."); return
        args.chunk = pending[0]
        print(f"[RESUME] next pending chunk: {args.chunk}  ({len(done)}/{len(plan)} done)")

    if not args.chunk:
        print("No chunk specified. Use --chunk or --resume."); return

    if args.chunk in done:
        print(f"chunk {args.chunk} already done — skipping"); return

    raw_dir = (ROOT / cfg["paths"]["raw_data_dir"]).resolve()
    print(f"[chunk={args.chunk}] loading batches ...")
    batches = DL.load_all_batches(str(raw_dir), n_batches=cfg["dataset"]["n_batches"])

    t0 = time.time()
    if args.chunk.startswith("p2_s"):
        seed_idx = int(args.chunk.split("_s")[1])
        rows = run_p2_chunk(seed_idx, cfg, batches, args.device)
        append_csv(bench_csv, BENCH_HEADERS, rows)
        print(f"[chunk={args.chunk}] benchmark rows appended: {len(rows)}")

    elif args.chunk.startswith("p3_"):
        # p3_b{batch_id}_s{seed_idx}
        parts = args.chunk.split("_")
        batch_id = int(parts[1][1:]); seed_idx = int(parts[2][1:])
        rows = run_p3_chunk(batch_id, seed_idx, cfg, batches, args.device)
        append_csv(drift_csv, DRIFT_HEADERS, rows)
        print(f"[chunk={args.chunk}] drift rows appended: {len(rows)}")

    elif args.chunk == "p4":
        # require all p2 + p3 chunks done
        prereq = [c for c in plan if c != "p4" and c not in done]
        if prereq:
            print(f"p4 blocked — pending: {prereq[:5]}..."); return
        summary = run_p4(cfg, results_dir)
        out = results_dir / "experiment_summary.json"
        out.write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                  default=lambda o: bool(o) if hasattr(o, "__bool__") else str(o)))
        print(f"summary written: {out}")
        print(json.dumps(summary, indent=2,
                         default=lambda o: bool(o) if hasattr(o, "__bool__") else str(o))[:1500])
    else:
        print(f"unknown chunk: {args.chunk}"); return

    done.add(args.chunk)
    save_progress(progress_file, done)
    elapsed = time.time() - t0
    print(f"[chunk={args.chunk}] done in {elapsed:.1f}s ({len(done)}/{len(plan)})")


if __name__ == "__main__":
    main()
