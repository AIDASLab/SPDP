#!/usr/bin/env bash

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set. Please export it before running."
  exit 1
fi

FINAL_S_LIST=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8)
S1_LIST=(0.05 0.1 0.15 0.2 0.25 0.3 0.4 0.55)

METHOD="wanda"
BASE_MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
TASKS="ruler"
BATCH_SIZE=4
DTYPE="float16"
DEVICE="auto"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29514}"
LIMIT=32
MAX_SEQ_LENGTHS="8192"
MODEL_MAX_LENGTH=131072
MAX_NEW_TOKENS=128
PRUNE_SEQ_LEN=32768
YARN_FACTOR=4.0
YARN_ORIG_MAX_POS=32768
YARN_MAX_POS=131072
DATA_ROOT="${SPDP_HOME}/TEAL/benchmark/ruler_data/data/qwen"
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE_BASE="${OUTPUT_DIR}/spdp_ruler_tp_yarn"

if [[ "${#FINAL_S_LIST[@]}" -ne "${#S1_LIST[@]}" ]]; then
  echo "ERROR: FINAL_S_LIST and S1_LIST must have the same length." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

if [[ ! -d "${DATA_ROOT}" ]]; then
  echo "Missing ${DATA_ROOT}."
  echo "Run: bash ${SPDP_HOME}/TEAL/scripts/baseline/generate_ruler_synthetic_dense.sh"
  exit 1
fi

TOTAL_CASES="${#FINAL_S_LIST[@]}"
echo ">>> TP rendezvous: MASTER_ADDR=${MASTER_ADDR}, MASTER_PORT=${MASTER_PORT}, NPROC_PER_NODE=${NPROC_PER_NODE}"
echo ">>> CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
echo ">>> Starting SPDP RULER TP YaRN sweep (seq_len=${MAX_SEQ_LENGTHS}, total=${TOTAL_CASES})"

for idx in "${!FINAL_S_LIST[@]}"; do
  step=$((idx + 1))
  final_s="${FINAL_S_LIST[$idx]}"
  s1="${S1_LIST[$idx]}"
  LOG_FILE="${LOG_FILE_BASE}_${final_s}_${s1}.log"

  echo ">>> [${step}/${TOTAL_CASES}] Running SPDP RULER TP YaRN final_s=${final_s}, s1=${s1}"
  CMD=(
    torchrun
    --nproc-per-node "${NPROC_PER_NODE}"
    --master-addr "${MASTER_ADDR}"
    --master-port "${MASTER_PORT}"
    "${SPDP_HOME}/TEAL/benchmark/run_spdp_ruler_tp.py"
    --final-s "${final_s}"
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

  if ! "${CMD[@]}"; then
    echo ">>> [${step}/${TOTAL_CASES}] Failed SPDP RULER TP YaRN: final_s=${final_s}, s1=${s1}, log=${LOG_FILE}"
    exit 1
  fi
  echo ">>> [${step}/${TOTAL_CASES}] Done SPDP RULER TP YaRN: final_s=${final_s}, s1=${s1}"
done

echo ">>> Completed SPDP RULER TP YaRN sweep (seq_len=${MAX_SEQ_LENGTHS})."
