#!/usr/bin/env bash
#
# Reproduce the CINN coverage Excel report from scratch.
#
# Runs the pipeline from benchmark/cinn/README.md:
#   1. prepare labelled inputs and the registered-weight manifest
#   2. fixed-batch accuracy matrix (train + infer, eager vs CINN)
#   3. full-epoch training matrix
#   4. build cinn_report.xlsx
#
# Prerequisites (see README "在新机器复现全量批测"): Linux NVIDIA GPU, Python 3.10,
# CUDA 12.6, PaddlePaddle GPU 3.3.1, ijson and openpyxl installed.
#
# Override the working directory and GPUs with CINN_WORK / CINN_GPUS, e.g.:
#   CINN_WORK=./output/cinn-reproduce CINN_GPUS=0,1 ./benchmark/cinn/reproduce_report.sh

set -euo pipefail

cd "$(dirname "$0")/../.."

WORK_DIR="${CINN_WORK:-$PWD/output/cinn-reproduce}"
GPUS="${CINN_GPUS:-0}"

export PADDLEMATERIALS_ASSET_HOME="${PADDLEMATERIALS_ASSET_HOME:-$WORK_DIR/assets}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

# 1. Prepare labelled inputs and the 79-weight manifest.
python benchmark/cinn/prepare_inputs.py --work-dir "$WORK_DIR"
python benchmark/cinn/prepare_registry.py --work-dir "$WORK_DIR"

# 2. Fixed-batch accuracy matrix (train + infer, eager vs CINN).
#    A non-zero exit means at least one pair failed the accuracy tolerance;
#    the results are still written, so the script continues.
python benchmark/cinn/run_accuracy_matrix.py \
  --manifest "$WORK_DIR/registered_accuracy_cases.json" \
  --gpus "$GPUS" \
  --steps 1 --repeats 3 --warmup 1 --seed 2026 \
  --atol 1e-5 --rtol 1e-4 --timeout 14400 \
  --cache-root "$WORK_DIR/packages/accuracy" \
  --output-dir "$WORK_DIR/accuracy" || true

# 3. Full-epoch training matrix (76 trainable weights).
python benchmark/cinn/prepare_epoch.py --work-dir "$WORK_DIR/epoch"
python benchmark/cinn/run_accuracy_matrix.py --full-train-epoch \
  --manifest "$WORK_DIR/epoch/full_epoch_cases.json" \
  --gpus "$GPUS" --mlip-train-capture sot --timeout 86400 \
  --cache-root "$WORK_DIR/packages/epoch" \
  --output-dir "$WORK_DIR/full_train_epoch" || true

# 4. Build the single-sheet Excel report.
python benchmark/cinn/build_report.py \
  --manifest "$WORK_DIR/registered_accuracy_cases.json" \
  --output-dir "$WORK_DIR/accuracy" \
  --full-epoch-dir "$WORK_DIR/full_train_epoch" \
  --xlsx "$WORK_DIR/cinn_report.xlsx"

echo "Report written to $WORK_DIR/cinn_report.xlsx"
