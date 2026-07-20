#!/usr/bin/env bash

MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
LM_TASKS="gsm8k"
LM_BATCH=32
LM_DTYPE="float16"
NUM_FEWSHOT=5
RUN_NAME="baseline_${LM_TASKS//,/}"
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE="${OUTPUT_DIR}/lmeval_${RUN_NAME}.log"

mkdir -p "${OUTPUT_DIR}"

CMD=(
  python "${SPDP_HOME}/TEAL/benchmark/run_lmeval.py"
  --model "${MODEL}"
  --lm-tasks "${LM_TASKS}"
  --lm-batch "${LM_BATCH}"
  --lm-dtype "${LM_DTYPE}"
  --num-fewshot "${NUM_FEWSHOT}"
  --output-dir "${OUTPUT_DIR}"
  --log-file "${LOG_FILE}"
  --run-name "${RUN_NAME}"
)

echo ">>> Running baseline lm-eval: model=${MODEL}, tasks=${LM_TASKS}, num_fewshot=${NUM_FEWSHOT}"
"${CMD[@]}"
