# 5-seed model weights

Sandbox disk constraints (186 MB free at run completion) prevented saving full
model checkpoint files (.pth) for each (model × seed) combination. The training
pipeline is fully deterministic — seeds {17, 42, 113, 271, 314} are documented
in `config.yaml` and `run_table3_correction.py`, and the exact same model
weights can be reproduced by running:

    pip install -r requirements.txt --break-system-packages
    python run_table3_correction.py --model litesensor       # 5 seeds × 100 epochs
    python run_table3_correction.py --model resnet1d
    python run_table3_correction.py --model inceptiontime1d
    python run_table3_correction.py --model mobilenet1d --bs 32

Aggregate results are in `data_results/raw_table3_correction.csv`. Per-trial
val/test accuracies + parameter counts + inference latencies preserved.

KD-DM v3 drift compensation seeds & full trial CSV in `data_results/v3_kd_full/`.
