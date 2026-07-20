#!/usr/bin/env bash

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set. Please export it before running."
  exit 1
fi

S1_LIST=(0.1 0.2 0.3 0.4 0.5)

METHOD="wanda"
MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
TASKS="ruler"
BATCH_SIZE=1
DTYPE="float16"
DEVICE="auto"
LIMIT=32
MAX_SEQ_LENGTHS="4096,8192,16384,32768,65536,131072"
MODEL_MAX_LENGTH=131072
MAX_NEW_TOKENS=128
DATA_ROOT="${SPDP_HOME}/TEAL/benchmark/ruler_data/data/qwen"
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE_BASE="${OUTPUT_DIR}/dp_ruler_dense"

mkdir -p "${OUTPUT_DIR}"

if [[ ! -d "${DATA_ROOT}" ]]; then
  echo "Missing ${DATA_ROOT}."
  echo "Run: bash ${SPDP_HOME}/TEAL/scripts/baseline/generate_ruler_synthetic_dense.sh"
  exit 1
fi

for s1 in "${S1_LIST[@]}"; do
  LOG_FILE="${LOG_FILE_BASE}_${s1}.log"

  echo ">>> Running DP RULER s1=${s1} (method=${METHOD}, model=${MODEL})"
  CMD=(
  python "${SPDP_HOME}/TEAL/benchmark/run_dp_ruler_dense.py" \
    --s1 "${s1}" \
    --method "${METHOD}" \
    --model "${MODEL}" \
    --tasks "${TASKS}" \
    --batch-size "${BATCH_SIZE}" \
    --dtype "${DTYPE}" \
    --device "${DEVICE}" \
    --max-seq-lengths "${MAX_SEQ_LENGTHS}" \
    --model-max-length "${MODEL_MAX_LENGTH}" \
    --max-new-tokens "${MAX_NEW_TOKENS}" \
    --limit "${LIMIT}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${OUTPUT_DIR}" \
    --log-file "${LOG_FILE}"
  )
  "${CMD[@]}"
done
