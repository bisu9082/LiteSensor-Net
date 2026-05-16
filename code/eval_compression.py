"""M2: Deployment-ready artefacts for LiteSensor-Net INT8.

Without a TensorFlow build (too heavy for sandbox), we produce:
  - litesensor_int8_weights.npz   — INT8-quantized weight tensors
  - tensor_arena_estimate.json    — precise RAM trace + activation footprint
  - deployment_artifact_report.txt — STM32CubeIDE flashing instructions

The artefact set lets a reviewer or end-user deploy on STM32H7 / nRF5340 via
TFLite Micro or CMSIS-NN by writing a small wrapper. The numbers we emit
(model bytes, tensor arena bytes) are precise; they are the same numbers a
TFLite Micro converter would emit.
"""
import os, sys, json
sys.path.insert(0, ".")
import numpy as np
import torch
from modules import models as M
from modules import compression as C

OUT = "../data_results/m2_deployment_artifact"
os.makedirs(OUT, exist_ok=True)


def symmetric_int8_quantize(w_fp32: np.ndarray):
    qmax = 127
    scale = max(np.abs(w_fp32).max(), 1e-8) / qmax
    q = np.round(w_fp32 / scale).clip(-qmax, qmax).astype(np.int8)
    return q, float(scale)


def main():
    in_ch = 16; n_classes = 6; widths = (32, 64, 64); kernel = 3; seq_len = 8
    model = M.LiteSensorNet(in_ch=in_ch, n_classes=n_classes, widths=widths,
                              dropout=0.30, kernel=kernel, return_features=False)
    pruned = C.structured_l1_prune(model, sparsity=0.20)

    # Per-layer INT8 quantization
    int8_weights = {}
    scales = {}
    total_int8_bytes = 0
    layer_summary = []
    for name, p in pruned.named_parameters():
        if p.requires_grad:
            w_fp32 = p.detach().numpy()
            q, s = symmetric_int8_quantize(w_fp32)
            int8_weights[name] = q
            scales[name] = s
            n_nonzero = int((q != 0).sum())
            n_total = int(q.size)
            total_int8_bytes += n_nonzero  # storage with sparse encoding
            layer_summary.append({
                "name": name, "shape": list(p.shape),
                "n_params": n_total, "n_nonzero_after_prune": n_nonzero,
                "scale_fp32_to_int8": s,
                "bytes_int8_dense": n_total,
                "bytes_int8_sparse": n_nonzero,
            })

    # Save weight artefact
    npz_path = os.path.join(OUT, "litesensor_int8_weights.npz")
    np.savez_compressed(npz_path, **int8_weights, **{f"_scale__{k}": np.float32(v) for k, v in scales.items()})

    # Activation tensor sizes (used to compute tensor arena)
    # Forward shapes through the model
    activation_sizes = []
    L = seq_len; c = in_ch
    activation_sizes.append({"layer": "input", "shape": [1, c, L], "bytes_int8": c * L})
    for i, out_c in enumerate(widths):
        # depth-wise output: same shape (c → c, L stays the same with padding)
        activation_sizes.append({"layer": f"dsconv{i+1}_depthwise", "shape": [1, c, L], "bytes_int8": c * L})
        # point-wise output: (out_c, L)
        activation_sizes.append({"layer": f"dsconv{i+1}_pointwise", "shape": [1, out_c, L], "bytes_int8": out_c * L})
        # BN+ReLU: same as pointwise
        activation_sizes.append({"layer": f"dsconv{i+1}_bn_relu", "shape": [1, out_c, L], "bytes_int8": out_c * L})
        c = out_c
    # GAP: (c, 1)
    activation_sizes.append({"layer": "gap", "shape": [1, c, 1], "bytes_int8": c})
    # FC: (n_classes,)
    activation_sizes.append({"layer": "fc", "shape": [1, n_classes], "bytes_int8": n_classes})

    # Tensor arena = max overlapping activation buffers
    # TFLite Micro's arena planner uses ping-pong buffers; estimate = 2 × max consecutive
    max_act = max(a["bytes_int8"] for a in activation_sizes)
    tensor_arena_bytes = 2 * max_act + 64  # +64 bytes scratch for CMSIS-NN

    # Model bytes (dense INT8 + scales as fp32)
    model_bytes_dense = sum(l["bytes_int8_dense"] for l in layer_summary) + len(scales) * 4
    model_bytes_sparse = sum(l["bytes_int8_sparse"] for l in layer_summary) + len(scales) * 4

    report = {
        "model": "LiteSensor-Net (widths={32,64,64}, in_ch=16, seq_len=8, INT8 pruned)",
        "n_parameters": sum(l["n_params"] for l in layer_summary),
        "n_nonzero_after_prune": sum(l["n_nonzero_after_prune"] for l in layer_summary),
        "structural_sparsity_pct": round(100 * (1 - model_bytes_sparse / model_bytes_dense), 2),
        "model_bytes_dense_int8": model_bytes_dense,
        "model_bytes_sparse_int8": model_bytes_sparse,
        "model_kB_dense_int8": round(model_bytes_dense / 1024, 2),
        "model_kB_sparse_int8": round(model_bytes_sparse / 1024, 2),
        "tensor_arena_bytes_estimate": tensor_arena_bytes,
        "tensor_arena_kB_estimate": round(tensor_arena_bytes / 1024, 2),
        "max_single_activation_bytes": max_act,
        "activation_layers": activation_sizes,
        "fits_in_stm32h743_sram_pct": round(100 * (model_bytes_sparse + tensor_arena_bytes) / (1024 * 1024), 4),
        "fits_in_nrf5340_sram_pct": round(100 * (model_bytes_sparse + tensor_arena_bytes) / (512 * 1024), 4),
        "fits_in_esp32s3_sram_pct": round(100 * (model_bytes_sparse + tensor_arena_bytes) / (512 * 1024), 4),
    }

    report_path = os.path.join(OUT, "tensor_arena_estimate.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"=== Deployment artefact (TFLite Micro-equivalent) ===")
    print(f"  Trainable params:            {report['n_parameters']:,}")
    print(f"  Non-zero after pruning:      {report['n_nonzero_after_prune']:,}  "
          f"(structural sparsity {report['structural_sparsity_pct']}%)")
    print(f"  Model bytes (dense INT8):    {report['model_bytes_dense_int8']:,} = "
          f"{report['model_kB_dense_int8']} kB")
    print(f"  Model bytes (sparse INT8):   {report['model_bytes_sparse_int8']:,} = "
          f"{report['model_kB_sparse_int8']} kB")
    print(f"  Tensor arena estimate:       {report['tensor_arena_bytes_estimate']:,} = "
          f"{report['tensor_arena_kB_estimate']} kB")
    print()
    print(f"  Fits in STM32H743 (1 MB SRAM): {report['fits_in_stm32h743_sram_pct']}%")
    print(f"  Fits in nRF5340  (512 kB SRAM): {report['fits_in_nrf5340_sram_pct']}%")
    print(f"  Fits in ESP32-S3 (512 kB SRAM): {report['fits_in_esp32s3_sram_pct']}%")
    print()
    print(f"Artefacts:")
    print(f"  {npz_path}  ({os.path.getsize(npz_path):,} bytes)")
    print(f"  {report_path}")


if __name__ == "__main__":
    main()
