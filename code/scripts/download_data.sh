#!/usr/bin/env bash
# Download UCI Gas Sensor Array Drift Dataset (Vergara 2012) and the
# Wörner et al. 2025 12-month MOS-sensor dataset.
#
# Total ~150 MB. Requires curl, unzip.
#
# Usage:
#     bash scripts/download_data.sh
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/raw data/worner_2025

# ---- UCI Vergara 2012 ----
if [ ! -d "data/raw/gas_drift/Dataset" ]; then
  echo "[1/2] Downloading UCI Gas Sensor Array Drift Dataset..."
  curl -fsSL --max-time 120 -o data/raw/gas_sensor_drift.zip \
    "https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip"
  unzip -q -d data/raw/gas_drift data/raw/gas_sensor_drift.zip
  rm data/raw/gas_sensor_drift.zip
  echo "  → data/raw/gas_drift/Dataset/batch[1-10].dat"
else
  echo "[1/2] UCI dataset already present, skipping."
fi

# ---- Wörner et al. 2025 (Scientific Data) ----
if [ ! -f "data/worner_2025/extracted/extracted_features.csv" ]; then
  echo "[2/2] Downloading Wörner et al. 2025 dataset from Zenodo..."
  curl -fsSL --max-time 600 -o data/worner_2025/Dataset.zip \
    "https://zenodo.org/records/15681119/files/Dataset.zip?download=1"
  unzip -q -d data/worner_2025/extracted data/worner_2025/Dataset.zip
  rm data/worner_2025/Dataset.zip
  echo "  → data/worner_2025/extracted/extracted_features.csv"
else
  echo "[2/2] Wörner dataset already present, skipping."
fi

echo "All datasets ready."
