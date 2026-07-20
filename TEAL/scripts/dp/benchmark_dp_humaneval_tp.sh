#!/usr/bin/env bash

# Humaneval uses `code_eval`; run only in a sandboxed environment.
export HF_ALLOW_CODE_EVAL="1"

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set. Please export it before running."
fi

S1_LIST=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8)

METHOD="wanda"
MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
LM_TASKS="humaneval"
LM_BATCH=64
# LM_MAX_BATCH_SIZE=32
LM_DTYPE="float16"
LM_DEVICE="tp"
NUM_FEWSHOT=0
CHAT_SYSTEM_PROMPT="You are a helpful assistant."
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE_BASE="${OUTPUT_DIR}/dp_lmeval_${LM_TASKS}"

mkdir -p "${OUTPUT_DIR}"

TOTAL_CASES="${#S1_LIST[@]}"
echo ">>> Starting DP Humaneval sweep: model=${MODEL}, task=${LM_TASKS}, batch=${LM_BATCH}, max_batch=${LM_MAX_BATCH_SIZE}, total=${TOTAL_CASES}"

for idx in "${!S1_LIST[@]}"; do
  step=$((idx + 1))
  s1="${S1_LIST[$idx]}"
  LOG_FILE="${LOG_FILE_BASE}_${s1}.log"

  echo ">>> [${step}/${TOTAL_CASES}] Running DP Humaneval: s1=${s1} (method=${METHOD}, model=${MODEL})"
  if ! torchrun --nproc-per-node 4 "${SPDP_HOME}/TEAL/benchmark/run_dp_lmeval_tp.py" \
    --s1 "${s1}" \
    --method "${METHOD}" \
    --model "${MODEL}" \
    --lm-tasks "${LM_TASKS}" \
    --lm-batch "${LM_BATCH}" \
    --lm-max-batch-size "${LM_MAX_BATCH_SIZE}" \
    --lm-dtype "${LM_DTYPE}" \
    --lm-device "${LM_DEVICE}" \
    --num-fewshot "${NUM_FEWSHOT}" \
    --use-chat-template \
    --chat-system-prompt "${CHAT_SYSTEM_PROMPT}" \
    --output-dir "${OUTPUT_DIR}" \
    --log-file "${LOG_FILE}"; then
    echo ">>> [${step}/${TOTAL_CASES}] Failed DP Humaneval: s1=${s1}, log=${LOG_FILE}"
    exit 1
  fi
  echo ">>> [${step}/${TOTAL_CASES}] Done DP Humaneval: s1=${s1}"
done

echo ">>> Completed DP Humaneval sweep (${TOTAL_CASES} runs)."
