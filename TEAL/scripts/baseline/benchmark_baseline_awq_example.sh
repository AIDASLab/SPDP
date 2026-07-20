#!/usr/bin/env bash

# Run a baseline short generation sanity test for Qwen3-32B-AWQ.

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set; please export it before running." >&2
fi

BASE_MODEL="Qwen/Qwen3-32B-AWQ"
PROMPT="Write a short sentence about quantization."
GPU_IDX=0
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE="${OUTPUT_DIR}/baseline_awq_example_$(basename "${BASE_MODEL}").log"

mkdir -p "${OUTPUT_DIR}"

echo ">>> Running baseline AWQ example: model=${BASE_MODEL}, gpu=${GPU_IDX}, prompt='${PROMPT}'"
python "${SPDP_HOME}/TEAL/quant/run_awq_example.py" \
  --base-model "${BASE_MODEL}" \
  --prompt "${PROMPT}" \
  --gpu-idx "${GPU_IDX}" \
  --cache-dir "${SPDP_HOME}/llm_weights" \
  --max-new-tokens 128 \
  --temperature 0.7 \
  --top-p 0.9 \
  > "${LOG_FILE}"

echo "Output saved to ${LOG_FILE}"
