#!/usr/bin/env bash

# Sweep static pruning PPL over sparsity 0.10–0.80 step 0.05 (no quantization).
# No set -e/pipefail to match existing benchmark style.

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set; please export it before running." >&2
fi

METHOD="wanda"
BASE_MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B (case-insensitive)
OUTPUT_DIR="${SPDP_HOME}/results"

if [[ "${BASE_MODEL,,}" == "meta-llama/llama-2-7b-hf" ]]; then
  BASE_TAG="llama2_7b"
elif [[ "${BASE_MODEL,,}" == "qwen/qwen3-32b" ]]; then
  BASE_TAG="qwen3_32b"
else
  echo "Unsupported BASE_MODEL: ${BASE_MODEL}" >&2
fi

LOG_FILE_BASE="${OUTPUT_DIR}/sp_ppl_${BASE_TAG}"

S1_LIST=(0.05 0.15 0.25 0.55)
# for s1 in $(seq 0.10 0.10 0.80); do
#   S1_LIST+=("${s1}")
# done

for s1 in "${S1_LIST[@]}"; do
  LOG_FILE="${LOG_FILE_BASE}_${s1}.log"
  echo ">>> Running SP PPL s1=${s1} (method=${METHOD})"
  python "${SPDP_HOME}/TEAL/run_sp.py" \
    --s1 "${s1}" \
    --method "${METHOD}" \
    --seq-len 2048 \
    --base-model "${BASE_MODEL}" \
    --output-dir "${OUTPUT_DIR}" \
    --log-file "${LOG_FILE}"
done
