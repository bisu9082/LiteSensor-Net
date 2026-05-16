# LiteSensor-Net Code

This directory contains the Python code for the revised LiteSensor-Net reproducibility package.

## Main Files

- `eval_benchmark.py`: benchmark models for the six-metric table.
- `eval_classification.py`: classification and per-class metric evaluation.
- `eval_compression.py`: INT8 quantization and pruning ablation.
- `eval_drift_taskA.py`: chronological Task A drift-compensation evaluation.
- `eval_drift_taskB.py`: Task B cumulative drift-compensation evaluation.
- `eval_calibration.py`: calibration and expected calibration error analysis.
- `modules/`: reusable model, data-loading, training, compression, evaluation, and KD-DM modules.
- `config.yaml`: central configuration for paths, seeds, hyperparameters, and split settings.
- `tests/`: smoke tests.

## Expected Working Directory

Run scripts from this `code/` directory.

```bash
python -m pip install -r requirements.txt
pytest tests -v
```

The default raw data path in `config.yaml` is:

```text
../data/raw/gas_drift/Dataset
```

The packaged raw result files are stored outside this directory at:

```text
../data_results
```

## Revised Interpretation

The revised manuscript no longer claims Task A accuracy superiority of KD-DM-20 over resource-matched DRCA-fair-20. Under chronological forward-chaining:

- NC: 38.66 +/- 14.50%
- KD-DM-20: 47.91 +/- 18.79%
- DRCA-fair-20: 49.53 +/- 17.46%
- KD-DM-20 vs DRCA-fair-20: Wilcoxon p = 0.97; Cohen's d = -0.09

The code is provided to support a reproducible edge-board-scale benchmark and deployment trade-off analysis.

