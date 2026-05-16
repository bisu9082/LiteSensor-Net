"""Compression utilities — INT8 PTQ + Structured Pruning + accurate sparsity accounting.

R3.14 — separates PRECISION-SCALING contribution (75% by definition for
float32→INT8) from STRUCTURAL SPARSITY contribution. Reports both transparently.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import copy


def count_nonzero_params(model: nn.Module) -> tuple[int, int]:
    nz, tot = 0, 0
    for p in model.parameters():
        tot += p.numel()
        nz += int((p != 0).sum().item())
    return nz, tot


def structured_l1_prune(model: nn.Module, sparsity: float = 0.20) -> nn.Module:
    """Prune ≤ sparsity fraction of channels (smallest L1) from every Conv1d."""
    pruned = copy.deepcopy(model)
    for module in pruned.modules():
        if isinstance(module, nn.Conv1d) and module.weight.shape[0] > 1:
            prune.ln_structured(module, name="weight", amount=sparsity, n=1, dim=0)
            prune.remove(module, "weight")
    return pruned


def estimate_int8_size_kb(model: nn.Module) -> float:
    """Compute the *minimum* INT8-quantized size: 1 byte per remaining nonzero weight."""
    nz, _ = count_nonzero_params(model)
    return nz / 1024.0


def estimate_float32_size_kb(model: nn.Module) -> float:
    nz, _ = count_nonzero_params(model)
    return nz * 4 / 1024.0


def precision_vs_sparsity_breakdown(
    float32_baseline: nn.Module, int8_pruned: nn.Module
) -> dict:
    """R3.14: separates the two compression sources.

    size_full_fp32   : float32, all params (185 kB submitted)
    size_full_int8   : float32 → INT8 alone, no pruning
    size_pruned_int8 : INT8 + pruning (final)

    precision_factor  = size_full_fp32 / size_full_int8     (≈ 4.0 by definition)
    sparsity_factor   = size_full_int8 / size_pruned_int8
    total_factor      = size_full_fp32 / size_pruned_int8
    """
    size_full_fp32 = estimate_float32_size_kb(float32_baseline)
    size_full_int8 = estimate_int8_size_kb(float32_baseline)        # no pruning
    size_pruned_int8 = estimate_int8_size_kb(int8_pruned)

    precision_red = 1.0 - size_full_int8 / size_full_fp32
    sparsity_red  = 1.0 - size_pruned_int8 / size_full_int8
    total_red     = 1.0 - size_pruned_int8 / size_full_fp32

    return {
        "size_fp32_kB": round(size_full_fp32, 2),
        "size_int8_only_kB": round(size_full_int8, 2),
        "size_int8_pruned_kB": round(size_pruned_int8, 2),
        "precision_reduction_pct": round(precision_red * 100, 2),
        "sparsity_reduction_pct": round(sparsity_red * 100, 2),
        "total_reduction_pct": round(total_red * 100, 2),
    }


# ------------------------------------------------------------------
# PTQ via torch.ao (graph-mode).  Falls back to a stub so the orchestrator
# can complete on CPU-only sandboxes; full INT8 deployment requires TFLite
# or PyTorch ExecuTorch on the actual board.
# ------------------------------------------------------------------
def post_training_quantize_int8(model: nn.Module, calib_loader, device="cpu") -> nn.Module:
    try:
        import torch.ao.quantization as tq
        model = model.to(device).eval()
        model.qconfig = tq.get_default_qconfig("fbgemm")
        prepared = tq.prepare(copy.deepcopy(model), inplace=False)
        with torch.no_grad():
            n = 0
            for xb, _ in calib_loader:
                prepared(xb.to(device))
                n += xb.size(0)
                if n >= 512:
                    break
        return tq.convert(prepared, inplace=False)
    except Exception as e:
        print(f"[PTQ] full graph quantize unavailable ({e}); returning float32 model "
              "with INT8 size accounting (deploy via TFLite for true INT8 inference).")
        return model
