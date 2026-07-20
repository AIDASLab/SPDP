#!/usr/bin/env bash

# Task : gsm8k, coqa, humaleval, ruler (with other bash files)

# Edit these lists to sweep over (final_s, s1) sparsity pairs.
# FINAL_S_LIST=(0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.5 0.55 0.6 0.65 0.7 0.75 0.8)
# S1_LIST=(0.05 0.05 0.05 0.05 0.05 0.1 0.1 0.15 0.2 0.25 0.25 0.3 0.35 0.4 0.45)
FINAL_S_LIST=(0.5)
S1_LIST=(0.2)

# If you want to limit sample size for debugging purpose, add --lm-limit tag.
METHOD="wanda"
BASE_MODEL="meta-llama/Llama-2-7b-hf"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B (case-insensitive)
LM_TASKS="gsm8k"
LM_BATCH=32
LM_DTYPE="float16"
LM_LIMIT=512
NUM_FEWSHOT=5
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE_BASE="${OUTPUT_DIR}/pruning_lmeval_${LM_TASKS}"

case "${BASE_MODEL,,}" in
  "meta-llama/llama-2-7b-hf") BASE_TAG="llama2_7b" ;;
  "qwen/qwen3-32b") BASE_TAG="qwen3_32b" ;;
  *) echo "Unsupported BASE_MODEL: ${BASE_MODEL}" >&2; exit 1 ;;
esac

if [ "${#FINAL_S_LIST[@]}" -ne "${#S1_LIST[@]}" ]; then
  echo "ERROR: FINAL_S_LIST and S1_LIST must have the same length." >&2
fi

for idx in "${!FINAL_S_LIST[@]}"; do
  final_s="${FINAL_S_LIST[$idx]}"
  s1="${S1_LIST[$idx]}"
  LOG_FILE="${LOG_FILE_BASE}_${final_s}_${s1}.log"
  RUN_NAME="spdp_${METHOD}_${LM_TASKS}_s${final_s}_s1_${s1}"
  CSV_NAME="spdp_lmeval_${LM_TASKS}_${final_s}_${s1}.csv"

  echo ">>> Running final_s=${final_s}, s1=${s1} (method=${METHOD}, base_model=${BASE_MODEL})"
  python "${SPDP_HOME}/TEAL/benchmark/run_pruning_lmeval.py" \
    --final-s "${final_s}" \
    --s1 "${s1}" \
    --method "${METHOD}" \
    --base-model "${BASE_MODEL}" \
    --eval-sparsity \
    --lm-tasks "${LM_TASKS}" \
    --lm-batch "${LM_BATCH}" \
    --lm-limit "${LM_LIMIT}" \
    --lm-dtype "${LM_DTYPE}" \
    --num-fewshot "${NUM_FEWSHOT}" \
    --csv-name "${CSV_NAME}" \
    --lm-device auto \
    --output-dir "${OUTPUT_DIR}" \
    --log-file "${LOG_FILE}" \
    --run-name "${RUN_NAME}" \
    --skip-ppl
done
