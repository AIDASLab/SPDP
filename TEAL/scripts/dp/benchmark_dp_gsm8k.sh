#!/usr/bin/env bash

S1_LIST=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8)

METHOD="wanda"
MODEL="meta-llama/Llama-2-7b-hf"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
LM_TASKS="gsm8k"
LM_BATCH=32
LM_DTYPE="float16"
NUM_FEWSHOT=5
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE_BASE="${OUTPUT_DIR}/dp_lmeval_${LM_TASKS}"

mkdir -p "${OUTPUT_DIR}"

for s1 in "${S1_LIST[@]}"; do
  LOG_FILE="${LOG_FILE_BASE}_${s1}.log"
  RUN_NAME="dp_${METHOD}_${LM_TASKS}_s1_${s1}"
  CSV_NAME="dp_lmeval_${LM_TASKS}_${s1}.csv"

  echo ">>> Running dp s1=${s1} (method=${METHOD}, model=${MODEL})"
  python "${SPDP_HOME}/TEAL/benchmark/run_dp_lmeval.py" \
    --s1 "${s1}" \
    --method "${METHOD}" \
    --model "${MODEL}" \
    --eval-sparsity \
    --lm-tasks "${LM_TASKS}" \
    --lm-batch "${LM_BATCH}" \
    --lm-dtype "${LM_DTYPE}" \
    --num-fewshot "${NUM_FEWSHOT}" \
    --run-name "${RUN_NAME}" \
    --csv-name "${CSV_NAME}" \
    --output-dir "${OUTPUT_DIR}" \
    --log-file "${LOG_FILE}"
done
