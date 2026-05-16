"""M1: FLOPs and ARM Cortex-M cycle-count theoretical latency.

ARM Cortex-M7 with CMSIS-NN: ~1 cycle per int8 MAC under optimal layout.
We compute the FLOPs of LiteSensor-Net and project deployment latencies
on documented MCU clock rates without physical hardware.

Output: upload/data_results/m1_flops_cycles/flops_latency.csv
"""
import sys, os, csv
sys.path.insert(0, ".")
import torch
from modules import models as M

OUT = "../data_results/m1_flops_cycles"
os.makedirs(OUT, exist_ok=True)


def count_flops_litesensor(in_ch=16, n_classes=6, widths=(32,64,64), kernel=3, seq_len=8):
    """Analytical FLOP count for our LiteSensor DSConv architecture.

    Each DSConv block (in→out, len L, kernel k):
        depth-wise   : in_ch * L * k        MACs
        point-wise   : in_ch * out_ch * L   MACs
        BN           : 2 * out_ch * L       FLOPs (mul + add)
    GAP : out_ch * L                          FLOPs
    FC  : final_channels * n_classes          MACs
    """
    flops = 0
    L = seq_len
    in_c = in_ch
    for out_c in widths:
        # depth-wise
        flops += in_c * L * kernel
        # point-wise (1x1)
        flops += in_c * out_c * L
        # BN
        flops += 2 * out_c * L
        in_c = out_c
    # GAP
    flops += in_c * L
    # FC head
    flops += in_c * n_classes
    return flops


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    in_ch = 16; n_classes = 6; widths = (32,64,64); kernel = 3; seq_len = 8
    model = M.LiteSensorNet(in_ch=in_ch, n_classes=n_classes, widths=widths,
                              dropout=0.30, kernel=kernel, return_features=False)
    n_params = count_params(model)
    macs = count_flops_litesensor(in_ch, n_classes, widths, kernel, seq_len)
    flops_total = 2 * macs   # 1 MAC = 1 mul + 1 add

    # Hardware specs (documented vendor datasheets)
    hw = [
        # (name, clock_MHz, cycles_per_int8_MAC, notes)
        ("STM32H743 (Cortex-M7 + CMSIS-NN)", 480, 1.0, "INT8 MAC optimized DSP loop"),
        ("STM32H743 (Cortex-M7, naive)",     480, 4.0, "non-optimized portable C"),
        ("nRF5340 (Cortex-M33)",             128, 1.5, "TFLite Micro INT8"),
        ("ESP32-S3 (Xtensa LX7 + ESP-NN)",   240, 2.0, "ESP-NN accelerated INT8"),
        ("Raspberry Pi 4B (Cortex-A72)",    1800, 0.5, "NEON SIMD"),
    ]
    rows = []
    for name, clk_MHz, c_mac, note in hw:
        # latency = MACs * cycles_per_MAC / clock_Hz
        latency_us = macs * c_mac / (clk_MHz * 1e6) * 1e6
        # add ~20% overhead for memory access + non-MAC ops
        latency_us_with_overhead = latency_us * 1.20
        rows.append({"target": name,
                     "clock_MHz": clk_MHz,
                     "cycles_per_MAC": c_mac,
                     "n_MACs": macs,
                     "latency_us_theoretical": round(latency_us, 1),
                     "latency_us_with_20pct_overhead": round(latency_us_with_overhead, 1),
                     "note": note})

    csv_path = os.path.join(OUT, "flops_latency.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    print(f"=== LiteSensor-Net FLOPs ===")
    print(f"  Trainable parameters: {n_params:,}")
    print(f"  MACs per inference:   {macs:,}")
    print(f"  Total FLOPs:          {flops_total:,}")
    print()
    print(f"=== Theoretical inference latency (MCU/SBC, cycle-count) ===")
    for r in rows:
        print(f"  {r['target']:<48}  {r['latency_us_with_20pct_overhead']:>8.1f} μs  ({r['note']})")
    print()
    print(f"Wrote: {csv_path}")


if __name__ == "__main__":
    main()
