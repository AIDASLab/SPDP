#!/usr/bin/env bash

# Sweep driver for pruning -> RTN quantization -> TEAL PPL.

# Edit these lists to sweep over (final_s, s1) sparsity pairs.
FINAL_S_LIST=(0.8 0.6 0.8 0.4 0.5 0.7)
S1_LIST=(0.3 0.3 0.1 0.3 0.3 0.3)

METHOD="wanda"
BITS=8
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE_BASE="${OUTPUT_DIR}/quant_rtn"
BASE_MODEL="meta-llama/Llama-2-7b-hf"

for final_s in "${FINAL_S_LIST[@]}"; do
  for s1 in "${S1_LIST[@]}"; do
    if (( $(echo "$s1 >= $final_s" | bc -l) )); then
      echo "Skipping s1=${s1} because it is not less than final_s=${final_s}"
      continue
    fi

    LOG_FILE="${LOG_FILE_BASE}_${final_s}_${s1}.log"

    echo ">>> Running final_s=${final_s}, s1=${s1} (method=${METHOD}, bits=${BITS})"
    python "${SPDP_HOME}/TEAL/quant/run_pruning_rtn.py" \
      --final-s "${final_s}" \
      --s1 "${s1}" \
      --method "${METHOD}" \
      --bits "${BITS}" \
      --base-model "${BASE_MODEL}" \
      --output-dir "${OUTPUT_DIR}" \
      --log-file "${LOG_FILE}"
  done
done
