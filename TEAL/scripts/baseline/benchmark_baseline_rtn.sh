#!/usr/bin/env bash

# Run baseline RTN (no pruning) PPL evaluation.

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set; please export it before running." >&2
fi

BASE_MODEL="meta-llama/Llama-2-7b-hf"
GPU_IDX=0
BITS=4
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE="${OUTPUT_DIR}/rtn_baseline_gpu${GPU_IDX}.log"

mkdir -p "${OUTPUT_DIR}"

echo ">>> Running baseline RTN PPL (model=${BASE_MODEL}, bits=${BITS}, gpu=${GPU_IDX})"
python3 "${SPDP_HOME}/TEAL/quant/run_rtn.py" \
  --base-model "${BASE_MODEL}" \
  --bits "${BITS}" \
  --gpu-idx "${GPU_IDX}" \
  --output-dir "${OUTPUT_DIR}" \
  --log-file "${LOG_FILE}"
