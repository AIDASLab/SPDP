#!/usr/bin/env bash

# Humaneval uses `code_eval`; run only in a sandboxed environment.
export HF_ALLOW_CODE_EVAL="1"

S1_LIST=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8)

METHOD="wanda"
BASE_MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
LM_TASKS="humaneval"
LM_BATCH=64
# LM_MAX_BATCH_SIZE=256
LM_DTYPE="float16"
LM_DEVICE="auto"
NUM_FEWSHOT=0
CHAT_SYSTEM_PROMPT="You are a helpful assistant."
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE_BASE="${OUTPUT_DIR}/sp_lmeval_${LM_TASKS}"

mkdir -p "${OUTPUT_DIR}"

for s1 in "${S1_LIST[@]}"; do
  LOG_FILE="${LOG_FILE_BASE}_${s1}.log"

  echo ">>> Running s1=${s1} (method=${METHOD}, base_model=${BASE_MODEL}, lm_device=${LM_DEVICE})"
  torchrun --nproc-per-node 4 "${SPDP_HOME}/TEAL/benchmark/run_sp_lmeval.py" \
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
    --log-file "${LOG_FILE}"
done
