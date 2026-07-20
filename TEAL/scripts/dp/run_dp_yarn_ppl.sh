#!/usr/bin/env bash

# Sweep dynamic pruning PPL over sparsity 0.10-0.80 step 0.05 with YaRN.

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set; please export it before running." >&2
fi

METHOD="wanda"
BASE_MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
OUTPUT_DIR="${SPDP_HOME}/results"
YARN_FACTOR=4.0
YARN_ORIG_MAX_POS=32768
YARN_MAX_POS=131072

if [[ "${BASE_MODEL,,}" == "meta-llama/llama-2-7b-hf" ]]; then
  BASE_TAG="llama2_7b"
elif [[ "${BASE_MODEL,,}" == "qwen/qwen3-32b" ]]; then
  BASE_TAG="qwen3_32b"
else
  echo "Unsupported BASE_MODEL: ${BASE_MODEL}" >&2
fi

LOG_FILE_BASE="${OUTPUT_DIR}/dp_yarn_ppl_${BASE_TAG}"

S_LIST=()
for s in $(seq 0.10 0.05 0.80); do
  S_LIST+=("${s}")
done

for s in "${S_LIST[@]}"; do
  LOG_FILE="${LOG_FILE_BASE}_${s}.log"
  echo ">>> Running DP YaRN PPL s=${s} (method=${METHOD})"
  python "${SPDP_HOME}/TEAL/run_dp.py" \
    --s "${s}" \
    --method "${METHOD}" \
    --base-model "${BASE_MODEL}" \
    --output-dir "${OUTPUT_DIR}" \
    --log-file "${LOG_FILE}" \
    --use-yarn \
    --yarn-factor "${YARN_FACTOR}" \
    --yarn-original-max-pos "${YARN_ORIG_MAX_POS}" \
    --yarn-max-pos "${YARN_MAX_POS}"
done
