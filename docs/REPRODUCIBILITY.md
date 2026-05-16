# Reproducibility Guide

This guide maps the revised manuscript claims to files in this GitHub upload package.

## Environment

Recommended:

```bash
cd code
python -m pip install -r requirements.txt
pytest tests -v
```

Alternative conda setup:

```bash
cd code
conda env create -f environment.yml
conda activate litesensor
```

## Data

Raw UCI batch files are included in:

```text
data/raw/gas_drift/Dataset/
```

Expected files:

```text
batch1.dat
batch2.dat
batch3.dat
batch4.dat
batch5.dat
batch6.dat
batch7.dat
batch8.dat
batch9.dat
batch10.dat
```

The dataset is the UCI Gas Sensor Array Drift Dataset. Cite DOI `10.24432/C5RP6W`.

## Manuscript Output Map

| Manuscript item | Script or file | Packaged output |
|---|---|---|
| Six-metric benchmark / Table 3 | `code/eval_benchmark.py`, `code/run_table3_correction.py` | `data_results/raw_table3_correction.csv`, `data_results/table3_summary.csv` |
| LiteSensor-Net classification metrics | `code/eval_classification.py` | `data_results/t6_t7_calibration/per_class_metrics.csv` |
| Compression ablation | `code/eval_compression.py`, `code/run_t4_loo.py` | `data_results/t4_loo/loo_results.csv` |
| QAT vs PTQ check | `code/run_t3_qat.py` | `data_results/t3_qat/raw_qat_vs_ptq.csv` |
| Calibration / ECE | `code/eval_calibration.py`, `code/run_t67.py` | `data_results/e_ece_tempscale/ece_before_after_temp.csv`, `data_results/t6_t7_calibration/calibration.csv` |
| Task A chronological drift | `code/eval_drift_taskA.py`, `code/analysis_main.py` | `data_results/v2_chronological/raw_results_drift.csv`, `data_results/v3_kd_full/raw_results_drift.csv` |
| Protocol sensitivity | `code/run_random_split_kdm.py` | `data_results/risk_mitigation/protocol_comparison.csv` |
| MCU analytical projection | `code/run_m1_flops_cycles.py` | `data_results/risk_mitigation/mcu_compatibility.csv`, `data_results/m1_flops_cycles/flops_latency.csv` |

## Fixed Seeds

The revised experiments use fixed seeds defined in `code/config.yaml`.

```text
17, 42, 113, 271, 314
```

Where only two seeds are listed in a legacy config block, use the script-specific defaults or the raw packaged outputs as the authoritative record for the revised tables.

## Validation Protocol

The revised drift protocol uses chronological forward-chaining. The target-batch adaptation pool is drawn from earlier measurements and the held-out test partition from later measurements. This avoids future-to-past leakage.

## Important Claim Boundary

This repository supports a benchmark and feasibility pipeline. It does not provide certified CBRN detection, direct live-agent validation, or physical Cortex-M microcontroller profiling.

