#!/usr/bin/env bash

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set. Please export it before running."
  exit 1
fi

MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
TASKS="ruler"
BATCH_SIZE=16
DTYPE="float16"
DEVICE="auto"
LIMIT=32
MAX_SEQ_LENGTHS="4096,8192,16384,32768,65536,131072"
MODEL_MAX_LENGTH=131072
MAX_NEW_TOKENS=128
DATA_ROOT="${SPDP_HOME}/TEAL/benchmark/ruler_data/data/qwen"
RUN_NAME="baseline_ruler_dense_qwen3_32b"
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE="${OUTPUT_DIR}/ruler_dense_${RUN_NAME}.log"
CSV_NAME="ruler_dense_results.csv"

mkdir -p "${OUTPUT_DIR}"

if [[ ! -d "${DATA_ROOT}" ]]; then
  echo "Missing ${DATA_ROOT}."
  echo "Run: bash ${SPDP_HOME}/TEAL/scripts/baseline/generate_ruler_synthetic_dense.sh"
  exit 1
fi

CMD=(
  python "${SPDP_HOME}/TEAL/benchmark/run_ruler_dense.py"
  --model "${MODEL}"
  --tasks "${TASKS}"
  --batch-size "${BATCH_SIZE}"
  --dtype "${DTYPE}"
  --device "${DEVICE}"
  --max-seq-lengths "${MAX_SEQ_LENGTHS}"
  --model-max-length "${MODEL_MAX_LENGTH}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --limit "${LIMIT}"
  --data-root "${DATA_ROOT}"
  --output-dir "${OUTPUT_DIR}"
  --csv-name "${CSV_NAME}"
  --log-file "${LOG_FILE}"
  --run-name "${RUN_NAME}"
)

echo ">>> Running dense RULER sweep: model=${MODEL}, seq_lengths=${MAX_SEQ_LENGTHS}, batch=${BATCH_SIZE}"
"${CMD[@]}"
