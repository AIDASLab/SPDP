#!/usr/bin/env bash

# Run dense (no quant, no sparsity) PPL evaluation.

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set; please export it before running." >&2
fi

# BASE_MODEL="meta-llama/Llama-2-70b-hf"
# BASE_MODEL="meta-llama/Llama-2-7b-hf"
BASE_MODEL="Qwen/Qwen3-32B"
OUTPUT_DIR="${SPDP_HOME}/results"
MODEL_TAG="$(basename "${BASE_MODEL}")"
LOG_FILE="${OUTPUT_DIR}/dense_ppl_${MODEL_TAG}.log"

mkdir -p "${OUTPUT_DIR}"

echo ">>> Running dense PPL (model=${BASE_MODEL})"
python3 "${SPDP_HOME}/TEAL/run_dense_ppl.py" \
  --base-model "${BASE_MODEL}" \
  --output-dir "${OUTPUT_DIR}" \
  --log-file "${LOG_FILE}" \
  --debug
