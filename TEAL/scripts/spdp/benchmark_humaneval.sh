#!/usr/bin/env bash

# Humaneval uses `code_eval`; run only in a sandboxed environment.
export HF_ALLOW_CODE_EVAL="1"

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set. Please export it before running."
  exit 1
fi

# Edit these lists to sweep over (final_s, s1) sparsity pairs.
FINAL_S_LIST=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8)
S1_LIST=(0.05 0.1 0.15 0.2 0.25 0.3 0.4 0.55)

METHOD="wanda"
BASE_MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
LM_TASKS="humaneval"
LM_BATCH="auto"
LM_MAX_BATCH_SIZE=32
LM_DTYPE="float16"
LM_DEVICE="auto"
NUM_FEWSHOT=0
CHAT_SYSTEM_PROMPT="You are a helpful assistant."
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE_BASE="${OUTPUT_DIR}/pruning_lmeval_${LM_TASKS}"

if [ "${#FINAL_S_LIST[@]}" -ne "${#S1_LIST[@]}" ]; then
  echo "ERROR: FINAL_S_LIST and S1_LIST must have the same length." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

TOTAL_CASES="${#FINAL_S_LIST[@]}"
echo ">>> Starting SPDP Humaneval sweep: model=${BASE_MODEL}, task=${LM_TASKS}, batch=${LM_BATCH}, max_batch=${LM_MAX_BATCH_SIZE}, total=${TOTAL_CASES}"

for idx in "${!FINAL_S_LIST[@]}"; do
  step=$((idx + 1))
  final_s="${FINAL_S_LIST[$idx]}"
  s1="${S1_LIST[$idx]}"
  LOG_FILE="${LOG_FILE_BASE}_${final_s}_${s1}.log"

  echo ">>> [${step}/${TOTAL_CASES}] Running SPDP Humaneval: final_s=${final_s}, s1=${s1} (method=${METHOD})"
  if ! python "${SPDP_HOME}/TEAL/benchmark/run_pruning_lmeval.py" \
    --final-s "${final_s}" \
    --s1 "${s1}" \
    --method "${METHOD}" \
    --base-model "${BASE_MODEL}" \
    --lm-tasks "${LM_TASKS}" \
    --lm-batch "${LM_BATCH}" \
    --lm-max-batch-size "${LM_MAX_BATCH_SIZE}" \
    --lm-dtype "${LM_DTYPE}" \
    --lm-device "${LM_DEVICE}" \
    --num-fewshot "${NUM_FEWSHOT}" \
    --use-chat-template \
    --chat-system-prompt "${CHAT_SYSTEM_PROMPT}" \
    --output-dir "${OUTPUT_DIR}" \
    --log-file "${LOG_FILE}" \
    --skip-ppl; then
    echo ">>> [${step}/${TOTAL_CASES}] Failed SPDP Humaneval: final_s=${final_s}, s1=${s1}, log=${LOG_FILE}"
    exit 1
  fi
  echo ">>> [${step}/${TOTAL_CASES}] Done SPDP Humaneval: final_s=${final_s}, s1=${s1}"
done

echo ">>> Completed SPDP Humaneval sweep (${TOTAL_CASES} runs)."
