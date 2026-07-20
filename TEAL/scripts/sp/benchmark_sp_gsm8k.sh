#!/usr/bin/env bash

S1_LIST=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8)

METHOD="wanda"
GPU_IDX=0
LM_TASKS="gsm8k"
LM_BATCH=32
LM_DTYPE="float16"
NUM_FEWSHOT=5
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE_BASE="${OUTPUT_DIR}/sp_lmeval_${LM_TASKS}"

mkdir -p "${OUTPUT_DIR}"

for s1 in "${S1_LIST[@]}"; do
  LOG_FILE="${LOG_FILE_BASE}_${s1}.log"

  echo ">>> Running s1=${s1} (method=${METHOD}, gpu=${GPU_IDX})"
  python "${SPDP_HOME}/TEAL/benchmark/run_sp_lmeval.py" \
    --s1 "${s1}" \
    --method "${METHOD}" \
    --gpu-idx "${GPU_IDX}" \
    --lm-tasks "${LM_TASKS}" \
    --lm-batch "${LM_BATCH}" \
    --lm-dtype "${LM_DTYPE}" \
    --num-fewshot "${NUM_FEWSHOT}" \
    --output-dir "${OUTPUT_DIR}" \
    --log-file "${LOG_FILE}"
done
