#!/usr/bin/env bash

# Sweep driver for pruning -> TEAL PPL with YaRN.

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set; please export it before running." >&2
fi

FINAL_S_LIST=($(seq 0.1 0.1 0.8))
S1_LIST=($(seq 0.05 0.05 0.8))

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

LOG_FILE_BASE="${OUTPUT_DIR}/spdp_yarn_ppl_${BASE_TAG}"

for final_s in "${FINAL_S_LIST[@]}"; do
  for s1 in "${S1_LIST[@]}"; do
    if (( $(echo "$s1 >= $final_s" | bc -l) )); then
      echo "Skipping s1=${s1} because it is not less than final_s=${final_s}"
      continue
    fi

    LOG_FILE="${LOG_FILE_BASE}_${final_s}_${s1}.log"
    echo ">>> Running SPDP YaRN PPL final_s=${final_s}, s1=${s1} (method=${METHOD})"
    python "${SPDP_HOME}/TEAL/run_pruning_ppl.py" \
      --final-s "${final_s}" \
      --s1 "${s1}" \
      --method "${METHOD}" \
      --seq-len 2048 \
      --base-model "${BASE_MODEL}" \
      --output-dir "${OUTPUT_DIR}" \
      --log-file "${LOG_FILE}" \
      --use-yarn \
      --yarn-factor "${YARN_FACTOR}" \
      --yarn-original-max-pos "${YARN_ORIG_MAX_POS}" \
      --yarn-max-pos "${YARN_MAX_POS}"
  done
done
