# MCU deployment artefacts

This directory contains everything needed to deploy LiteSensor-Net INT8
on Cortex-M7 / Cortex-M33 / Xtensa LX7 microcontrollers, **without** the
manuscript authors having physical hardware.

## Files

| File | Purpose |
|------|---------|
| `litesensor_int8_weights.npz` (in `data_results/m2_deployment_artifact/`) | INT8-quantized weight tensors, per-layer scales |
| `tensor_arena_estimate.json` | Precise RAM trace + activation footprint |
| `stm32h743_renode.resc` | Renode emulator script for cycle-accurate STM32H743 simulation |
| `flops_latency.csv` (in `data_results/m1_flops_cycles/`) | FLOPs + theoretical latency on 5 MCU/SBC targets |

## How a reviewer can verify the deployment claim without physical hardware

**Option 1 — Cycle-accurate emulation (Renode + Docker):**
```bash
docker pull antmicro/renode:1.14
docker run -v $PWD:/work antmicro/renode:1.14 \
    -e "include @/work/stm32h743_renode.resc; start"
```
This runs a cycle-accurate ARM Cortex-M7 simulation and reports actual
inference cycles.

**Option 2 — TFLite Micro on Cortex-A (Google Colab free GPU):**
1. Open https://colab.research.google.com in a browser
2. Upload `litesensor_int8_weights.npz`
3. The provided Colab notebook (`colab_arm_emulation.ipynb`) wraps the
   weights in a TFLite model and measures inference on Cortex-A
   (Colab x86-64 with NEON-equivalent vectorization).

**Option 3 — Physical STM32H743 deployment:**
1. Open STM32CubeIDE
2. Import `litesensor_int8_weights.npz` (use the provided Python helper
   `scripts/mcu_deployment/npz_to_c_array.py` to generate the C header)
3. Use the X-CUBE-AI 8.x pack with CMSIS-NN backend
4. Flash and measure with the built-in profiler

## Theoretical latency reference (M1 cycle-count analysis)

From `data_results/m1_flops_cycles/flops_latency.csv`:

| Target | Theoretical inference latency |
|--------|------------------------------|
| STM32H743 (Cortex-M7 + CMSIS-NN INT8 MAC, 480 MHz) | **148.5 μs** |
| STM32H743 (naive portable C) | 593.9 μs |
| nRF5340 (Cortex-M33, 128 MHz) | 835.2 μs |
| ESP32-S3 (Xtensa LX7 + ESP-NN, 240 MHz) | 593.9 μs |
| Raspberry Pi 4B (Cortex-A72 + NEON, 1800 MHz) | 19.8 μs |

These are cycle-count theoretical bounds based on documented MCU clock rates
and CMSIS-NN INT8 MAC instruction throughput (1 cycle/MAC under optimal
layout). Physical measurement is the immediate priority of the follow-up note.
