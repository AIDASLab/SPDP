#!/usr/bin/env bash

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set. Please export it before running."
  exit 1
fi

MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
TASKS="ruler"
BATCH_SIZE=8
DTYPE="float16"
DEVICE="auto"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29501}"
LIMIT=32
MAX_SEQ_LENGTHS="8192,16384,32768,65536,131072"
MODEL_MAX_LENGTH=131072
MAX_NEW_TOKENS=128
DATA_ROOT="${SPDP_HOME}/TEAL/benchmark/ruler_data/data/qwen"
RUN_NAME="baseline_ruler_tp_qwen3_32b"
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE="${OUTPUT_DIR}/ruler_tp_${RUN_NAME}.log"
CSV_NAME="ruler_tp_results.csv"

mkdir -p "${OUTPUT_DIR}"

if [[ ! -d "${DATA_ROOT}" ]]; then
  echo "Missing ${DATA_ROOT}."
  echo "Run: bash ${SPDP_HOME}/TEAL/scripts/baseline/generate_ruler_synthetic_dense.sh"
  exit 1
fi

CMD=(
  torchrun
  --nproc-per-node "${NPROC_PER_NODE}"
  --master-addr "${MASTER_ADDR}"
  --master-port "${MASTER_PORT}"
  "${SPDP_HOME}/TEAL/benchmark/run_ruler_tp.py"
  --model "${MODEL}"
  --tasks "${TASKS}"
  --batch-size "${BATCH_SIZE}"
  --dtype "${DTYPE}"
  --device "${DEVICE}"
  --max-seq-lengths "${MAX_SEQ_LENGTHS}"
  --model-max-length "${MODEL_MAX_LENGTH}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --limit "${LIMIT}"
  --data-root "${DATA_ROOT}"
  --output-dir "${OUTPUT_DIR}"
  --csv-name "${CSV_NAME}"
  --log-file "${LOG_FILE}"
  --run-name "${RUN_NAME}"
)

echo ">>> Running TP RULER sweep: model=${MODEL}, seq_lengths=${MAX_SEQ_LENGTHS}, batch=${BATCH_SIZE}"
echo ">>> Rendezvous: MASTER_ADDR=${MASTER_ADDR}, MASTER_PORT=${MASTER_PORT}, NPROC_PER_NODE=${NPROC_PER_NODE}"
echo ">>> CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
echo ">>> Tip: use a unique MASTER_PORT per concurrent TP job (29500, 29501, ...)."
"${CMD[@]}"
