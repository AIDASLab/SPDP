#!/usr/bin/env bash

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set. Please export it before running."
  exit 1
fi

S1_LIST=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8)

METHOD="wanda"
BASE_MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
TASKS="ruler"
BATCH_SIZE=1
DTYPE="float16"
DEVICE="auto"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29512}"
LIMIT=32
MAX_SEQ_LENGTHS="4096,8192,16384,32768,65536,131072"
MODEL_MAX_LENGTH=131072
MAX_NEW_TOKENS=128
PRUNE_SEQ_LEN=32768
YARN_FACTOR=4.0
YARN_ORIG_MAX_POS=32768
YARN_MAX_POS=131072
DATA_ROOT="${SPDP_HOME}/TEAL/benchmark/ruler_data/data/qwen"
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE_BASE="${OUTPUT_DIR}/sp_ruler_tp_yarn"

mkdir -p "${OUTPUT_DIR}"

if [[ ! -d "${DATA_ROOT}" ]]; then
  echo "Missing ${DATA_ROOT}."
  echo "Run: bash ${SPDP_HOME}/TEAL/scripts/baseline/generate_ruler_synthetic_dense.sh"
  exit 1
fi

echo ">>> TP rendezvous: MASTER_ADDR=${MASTER_ADDR}, MASTER_PORT=${MASTER_PORT}, NPROC_PER_NODE=${NPROC_PER_NODE}"
echo ">>> CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"

for s1 in "${S1_LIST[@]}"; do
  LOG_FILE="${LOG_FILE_BASE}_${s1}.log"

  echo ">>> Running SP RULER TP YaRN s1=${s1} (method=${METHOD}, base_model=${BASE_MODEL})"
  CMD=(
    torchrun
    --nproc-per-node "${NPROC_PER_NODE}"
    --master-addr "${MASTER_ADDR}"
    --master-port "${MASTER_PORT}"
    "${SPDP_HOME}/TEAL/benchmark/run_sp_ruler_tp.py"
    --s1 "${s1}"
    --method "${METHOD}"
    --base-model "${BASE_MODEL}"
    --tasks "${TASKS}"
    --batch-size "${BATCH_SIZE}"
    --dtype "${DTYPE}"
    --device "${DEVICE}"
    --max-seq-lengths "${MAX_SEQ_LENGTHS}"
    --model-max-length "${MODEL_MAX_LENGTH}"
    --max-new-tokens "${MAX_NEW_TOKENS}"
    --prune-seq-len "${PRUNE_SEQ_LEN}"
    --limit "${LIMIT}"
    --data-root "${DATA_ROOT}"
    --output-dir "${OUTPUT_DIR}"
    --log-file "${LOG_FILE}"
    --use-yarn
    --yarn-factor "${YARN_FACTOR}"
    --yarn-original-max-pos "${YARN_ORIG_MAX_POS}"
    --yarn-max-pos "${YARN_MAX_POS}"
  )
  "${CMD[@]}"
done
