#!/usr/bin/env bash
#
# Reproduce the CINN coverage Excel report from scratch.
#
# Runs the pipeline documented in benchmark/cinn/README.md:
#   1. prepare labelled inputs from the public archives
#   2. prepare the registered-weight manifest
#   3. fixed-batch accuracy matrix (train + infer, eager vs CINN)
#   4. full-epoch training matrix (unless --skip-epoch)
#   5. build the single-sheet cinn_report.xlsx
#
# Requirements: Linux NVIDIA GPU, Python 3.10, CUDA 12.6 and PaddlePaddle GPU
# 3.3.1 (see README "在新机器复现全量批测").  Model packages are downloaded
# automatically on first use; the public input archives (~6.11 GB) are
# downloaded by prepare_inputs.py.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CALL_DIR="$PWD"
cd "$REPO_ROOT"

WORK_DIR=""
GPUS="0"
MODELS=()
DATASET_ARGS=()
RESUME=0
SKIP_EPOCH=0
SKIP_PREPARE=0
SETUP_VENV=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: benchmark/cinn/reproduce_report.sh [options]

Runs the full CINN coverage pipeline and builds cinn_report.xlsx.

Options:
  --work-dir DIR     Working directory (default: ./output/cinn-reproduce)
  --gpus IDS         GPU ids passed to the runners (default: 0)
  --models NAMES...  Only test these registered models (space separated)
  --dataset NAME     Only prepare this input dataset (e.g. mp2024)
  --resume           Resume interrupted runs (reuse successful records)
  --skip-epoch       Skip the full-epoch training matrix
  --skip-prepare     Skip input/manifest preparation (manifest must exist)
  --setup-venv       Create a venv in WORK-DIR/venv and install dependencies
  --dry-run          Print the commands without executing them
  -h, --help         Show this help

Examples:
  benchmark/cinn/reproduce_report.sh --work-dir ./output/cinn-reproduce --gpus 0,1
  benchmark/cinn/reproduce_report.sh --models megnet_mp2024_train_130k_e_form \
      --dataset mp2024 --skip-epoch
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --work-dir) WORK_DIR="${2:?--work-dir needs a value}"; shift 2 ;;
    --gpus) GPUS="${2:?--gpus needs a value}"; shift 2 ;;
    --models)
      shift
      while [[ $# -gt 0 && "$1" != --* ]]; do
        MODELS+=("$1")
        shift
      done
      ;;
    --dataset) DATASET_ARGS+=(--dataset "${2:?--dataset needs a value}"); shift 2 ;;
    --resume) RESUME=1; shift ;;
    --skip-epoch) SKIP_EPOCH=1; shift ;;
    --skip-prepare) SKIP_PREPARE=1; shift ;;
    --setup-venv) SETUP_VENV=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ -z "$WORK_DIR" ]]; then
  WORK_DIR="$CALL_DIR/output/cinn-reproduce"
fi
case "$WORK_DIR" in
  /*) ;;
  *) WORK_DIR="$CALL_DIR/$WORK_DIR" ;;
esac

run() {
  printf '+ %s\n' "$*"
  if [[ $DRY_RUN -eq 0 ]]; then
    "$@"
  fi
}

run_tolerant() {
  printf '+ %s (non-zero exit tolerated)\n' "$*"
  if [[ $DRY_RUN -eq 0 ]]; then
    "$@" || true
  fi
}

if [[ $DRY_RUN -eq 0 ]]; then
  mkdir -p "$WORK_DIR"
fi

if [[ $SETUP_VENV -eq 1 ]]; then
  PYTHON_BIN="${PYTHON_BIN:-python3.10}"
  if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN=python3
  fi
  VENV_DIR="$WORK_DIR/venv"
  run "$PYTHON_BIN" -m venv "$VENV_DIR"
  if [[ $DRY_RUN -eq 0 ]]; then
    # shellcheck disable=SC1091
    source "$VENV_DIR/bin/activate"
  else
    printf '+ source %s/bin/activate\n' "$VENV_DIR"
  fi
  run python -m pip install --upgrade pip
  run python -m pip install paddlepaddle-gpu==3.3.1 \
    -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
  run python -m pip install -e .
  run python -m pip install ijson==3.3.0
  run python -m pip install -r benchmark/cinn/requirements-report.txt
fi

if [[ $DRY_RUN -eq 0 ]]; then
  python -c 'import paddle' 2>/dev/null || {
    echo "ERROR: PaddlePaddle is not importable in the current Python environment." >&2
    echo "See benchmark/cinn/README.md (在新机器复现全量批测), or pass --setup-venv." >&2
    exit 1
  }
  python -c 'import openpyxl' 2>/dev/null || {
    echo "ERROR: openpyxl is missing. Run: pip install -r benchmark/cinn/requirements-report.txt" >&2
    exit 1
  }
fi

export PADDLEMATERIALS_ASSET_HOME="${PADDLEMATERIALS_ASSET_HOME:-$WORK_DIR/assets}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

MANIFEST="$WORK_DIR/registered_accuracy_cases.json"
EPOCH_MANIFEST="$WORK_DIR/epoch/full_epoch_cases.json"
MODEL_ARGS=()
if [[ ${#MODELS[@]} -gt 0 ]]; then
  MODEL_ARGS=(--models "${MODELS[@]}")
fi
RESUME_ARGS=()
if [[ $RESUME -eq 1 ]]; then
  RESUME_ARGS=(--resume)
fi

if [[ $SKIP_PREPARE -eq 0 ]]; then
  run python benchmark/cinn/prepare_inputs.py --work-dir "$WORK_DIR" \
    ${DATASET_ARGS[@]+"${DATASET_ARGS[@]}"}
  run python benchmark/cinn/prepare_registry.py --work-dir "$WORK_DIR" \
    ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"}
elif [[ ! -f "$MANIFEST" ]]; then
  echo "ERROR: --skip-prepare was given but $MANIFEST does not exist." >&2
  exit 1
fi

echo "==> Fixed-batch accuracy matrix (train + infer)"
run_tolerant python benchmark/cinn/run_accuracy_matrix.py \
  --manifest "$MANIFEST" \
  --gpus "$GPUS" \
  --steps 1 --repeats 3 --warmup 1 --seed 2026 \
  --atol 1e-5 --rtol 1e-4 --timeout 14400 \
  --cache-root "$WORK_DIR/packages/accuracy" \
  --output-dir "$WORK_DIR/accuracy" \
  ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} \
  ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"}
if [[ $DRY_RUN -eq 0 && ! -f "$WORK_DIR/accuracy/comparison.json" ]]; then
  echo "ERROR: the fixed-batch matrix did not write comparison.json." >&2
  exit 1
fi

if [[ $SKIP_EPOCH -eq 0 ]]; then
  echo "==> Full-epoch training matrix"
  if [[ ! -f "$EPOCH_MANIFEST" ]]; then
    run python benchmark/cinn/prepare_epoch.py --work-dir "$WORK_DIR/epoch" \
      ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"}
  fi
  run_tolerant python benchmark/cinn/run_accuracy_matrix.py --full-train-epoch \
    --manifest "$EPOCH_MANIFEST" \
    --gpus "$GPUS" --mlip-train-capture sot --timeout 86400 \
    --cache-root "$WORK_DIR/packages/epoch" \
    --output-dir "$WORK_DIR/full_train_epoch" \
    ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} \
    ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"}
  if [[ $DRY_RUN -eq 0 && ! -f "$WORK_DIR/full_train_epoch/comparison.json" ]]; then
    echo "ERROR: the full-epoch matrix did not write comparison.json." >&2
    exit 1
  fi
fi

echo "==> Excel report"
REPORT_ARGS=(
  --manifest "$MANIFEST"
  --output-dir "$WORK_DIR/accuracy"
  --xlsx "$WORK_DIR/cinn_report.xlsx"
)
if [[ $SKIP_EPOCH -eq 0 && -d "$WORK_DIR/full_train_epoch" ]]; then
  REPORT_ARGS+=(--full-epoch-dir "$WORK_DIR/full_train_epoch")
fi
run python benchmark/cinn/build_report.py "${REPORT_ARGS[@]}"

echo
echo "Done."
echo "  Report:        $WORK_DIR/cinn_report.xlsx"
echo "  Fixed batch:   $WORK_DIR/accuracy/comparison.json"
if [[ $SKIP_EPOCH -eq 0 ]]; then
  echo "  Full epoch:    $WORK_DIR/full_train_epoch/comparison.json"
fi
