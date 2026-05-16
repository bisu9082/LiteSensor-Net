# LiteSensor-Net MDPI Reproducibility Package

This folder is prepared for GitHub upload with the code, raw data, and raw result files supporting the revised manuscript:

**Drift-Robust Lightweight Deep Learning for CBRN-Motivated Edge Gas-Sensor Classification: A Benchmark Study Using Open Gas Sensor Data**

Manuscript ID: `molecules-4274054`

## What This Repository Contains

- `code/`: Python source code, model definitions, evaluation scripts, configuration files, tests, and helper scripts.
- `data/raw/gas_drift/Dataset/`: raw UCI Gas Sensor Array Drift Dataset files (`batch1.dat` to `batch10.dat`).
- `data_results/`: raw CSV/JSON outputs used to support the revised manuscript tables, ablations, calibration analyses, and drift experiments.
- `docs/`: reproducibility notes, data dictionary, and mapping between paper claims and files.

## Scope and Claim Boundaries

This package supports a reproducible edge-board-scale gas-sensor benchmark. It does **not** validate live chemical warfare agent detection, and it does **not** report physical measurements on a true microcontroller. CBRN terminology is used as a motivating proxy-labeling framework based on physicochemical analogy. True CWA/simulant validation and Cortex-M-class on-device profiling remain future work.

## Headline Revised Results

The revised manuscript uses a chronological, resource-matched interpretation of drift compensation.

| Quantity | Revised value |
|---|---:|
| LiteSensor-Net accuracy | 92.63 +/- 2.02% |
| LiteSensor-Net macro-F1 | 0.898 |
| INT8 pruned model size | 5.99 kB |
| Raspberry Pi 4B latency | 6.3 ms |
| RAM footprint | 31.7 kB |
| Energy per inference | 0.04 mJ |
| Task A NC | 38.66 +/- 14.50% |
| Task A KD-DM-20 | 47.91 +/- 18.79% |
| Task A DRCA-fair-20 | 49.53 +/- 17.46% |
| KD-DM-20 vs DRCA-fair-20 | Wilcoxon p = 0.97; Cohen's d = -0.09 |

Interpretation: KD-DM-20 is **not** claimed to be more accurate than resource-matched DRCA-fair-20 in Task A. The contribution is the compact, fully profiled neural deployment trade-off and the reproducible chronological benchmark pipeline.

## Quick Start

Use Python 3.10 if possible.

```bash
cd code
python -m pip install -r requirements.txt
pytest tests -v
```

The raw UCI batch files are already included at:

```text
data/raw/gas_drift/Dataset/
```

The main configuration file is:

```text
code/config.yaml
```

## Reproducing Key Outputs

Run commands from the `code/` directory.

```bash
# Within-batch benchmark and Table 3 style outputs
python eval_benchmark.py

# Classification/per-class metrics
python eval_classification.py

# Compression ablation
python eval_compression.py

# Task A chronological drift experiment
python eval_drift_taskA.py --chunk p4

# Task B drift experiment
python eval_drift_taskB.py

# Calibration/ECE analysis
python eval_calibration.py
```

Some long-running scripts are chunked or resumable. See `code/README_run.md` and `docs/REPRODUCIBILITY.md` for the mapping between scripts and manuscript outputs.

## Data License and Citation

The UCI Gas Sensor Array Drift Dataset is publicly available from the UCI Machine Learning Repository:

- Vergara, A. Gas Sensor Array Drift Dataset. DOI: `10.24432/C5RP6W`.

Please cite the dataset source when using the raw `batch*.dat` files.

## Code License

Unless otherwise stated, the code in this package is released under the Apache License 2.0. See `LICENSE`.

