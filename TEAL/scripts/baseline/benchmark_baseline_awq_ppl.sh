#!/usr/bin/env bash

# Run baseline AWQ PPL evaluation for Qwen3-32B-AWQ (no pruning/quantization sweep).

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set; please export it before running." >&2
fi

BASE_MODEL="Qwen/Qwen3-32B-AWQ"
GPU_IDX=0
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE="${OUTPUT_DIR}/baseline_awq_ppl_$(basename "${BASE_MODEL}").log"

mkdir -p "${OUTPUT_DIR}"

echo ">>> Running baseline AWQ PPL: model=${BASE_MODEL}, gpu=${GPU_IDX}"
python "${SPDP_HOME}/TEAL/quant/run_awq.py" \
  --base-model "${BASE_MODEL}" \
  --gpu-idx "${GPU_IDX}" \
  --output-dir "${OUTPUT_DIR}" \
  --log-file "${LOG_FILE}" \
  --debug
