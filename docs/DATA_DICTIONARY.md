# Data Dictionary

## Raw UCI Gas Sensor Array Drift Dataset

Location:

```text
data/raw/gas_drift/Dataset/
```

Files:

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

Each row follows the sparse LIBSVM-like UCI format:

```text
class_label feature_index:value feature_index:value ...
```

The manuscript uses 128 raw features per measurement and selects 64 features for the LiteSensor-Net benchmark.

## Original UCI Class Labels

| UCI label | Gas |
|---:|---|
| 1 | Ethanol |
| 2 | Ethylene |
| 3 | Ammonia |
| 4 | Acetaldehyde |
| 5 | Acetone |
| 6 | Toluene |

## Proxy CBRN Labels Used in the Manuscript

These labels are a physicochemical proxy framing only. They do not imply toxicological equivalence or validated chemical warfare agent detection.

| UCI label | Proxy label |
|---:|---|
| 1 | CWA-I |
| 2 | CWA-V |
| 3 | CWA-N |
| 4 | CWA-L |
| 5 | CWA-I |
| 6 | CWA-B |

