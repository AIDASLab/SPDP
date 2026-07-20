#!/usr/bin/env bash

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set. Please export it before running."
fi

MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
LM_TASKS="ruler"
LM_BATCH="auto"
LM_MAX_BATCH_SIZE=32
LM_DTYPE="float16"
LM_DEVICE="auto"
LIMIT=32
MAX_SEQ_LENGTHS="4096,8192,16384,32768,65536,131072"
MODEL_MAX_LENGTH=131072  # Adjust down if hardware/model cannot handle the full sweep.
RUN_NAME="baseline_ruler_fullsweep_qwen3_32b"
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE="${OUTPUT_DIR}/lmeval_${RUN_NAME}.log"
CSV_NAME="lmeval_ruler_results.csv"

mkdir -p "${OUTPUT_DIR}"

CMD=(
  python "${SPDP_HOME}/TEAL/benchmark/run_ruler_lmeval.py"
  --model "${MODEL}"
  --lm-tasks "${LM_TASKS}"
  --lm-batch "${LM_BATCH}"
  --lm-max-batch-size "${LM_MAX_BATCH_SIZE}"
  --lm-dtype "${LM_DTYPE}"
  --lm-device "${LM_DEVICE}"
  --lm-limit "${LIMIT}"
  --max-seq-lengths "${MAX_SEQ_LENGTHS}"
  --model-max-length "${MODEL_MAX_LENGTH}"
  --output-dir "${OUTPUT_DIR}"
  --csv-name "${CSV_NAME}"
  --log-file "${LOG_FILE}"
  --run-name "${RUN_NAME}"
)

echo ">>> Running RULER sweep: model=${MODEL}, seq_lengths=${MAX_SEQ_LENGTHS}, batch=${LM_BATCH}"
"${CMD[@]}"
