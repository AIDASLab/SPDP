#!/usr/bin/env bash

# Chunk 3/4: tail of 0.7 + all 0.8

if [ -z "${SPDP_HOME}" ]; then
  echo "ERROR: SPDP_HOME is not set." >&2
fi

TORCH_CUDA_ARCH_LIST="8.0"  # Limit Quanto extension build to A100 (sm_80) and avoid sm_52 __hfma2 failure
export TORCH_CUDA_ARCH_LIST
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

METHOD="wanda"
BITS=4
OUTPUT_DIR="${SPDP_HOME}/results"
BASE_MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B (case-insensitive)
case "${BASE_MODEL,,}" in
  "meta-llama/llama-2-7b-hf") BASE_TAG="llama2_7b" ;;
  "qwen/qwen3-32b") BASE_TAG="qwen3_32b" ;;
  *) echo "Unsupported BASE_MODEL: ${BASE_MODEL}" >&2; exit 1 ;;
esac
LOG_FILE_BASE="${OUTPUT_DIR}/spqdp_ppl_${BASE_TAG}"

pairs=(
  "0.7 0.65"
  "0.8 0.05"
  "0.8 0.10"
  "0.8 0.15"
  "0.8 0.20"
  "0.8 0.25"
  "0.8 0.30"
  "0.8 0.35"
  "0.8 0.40"
  "0.8 0.45"
  "0.8 0.50"
  "0.8 0.55"
  "0.8 0.60"
  "0.8 0.65"
  "0.8 0.70"
  "0.8 0.75"
)

for pair in "${pairs[@]}"; do
  read -r final_s s1 <<< "${pair}"
  LOG_FILE="${LOG_FILE_BASE}_${final_s}_${s1}.log"

  echo ">>> Running final_s=${final_s}, s1=${s1} (method=${METHOD}, bits=${BITS})"
  python "${SPDP_HOME}/TEAL/quant/run_pruning_rtn.py" \
    --final-s "${final_s}" \
    --s1 "${s1}" \
    --method "${METHOD}" \
    --bits "${BITS}" \
    --load-device "cpu" \
    --run-device "cuda" \
    --base-model "${BASE_MODEL}" \
    --output-dir "${OUTPUT_DIR}" \
    --log-file "${LOG_FILE}" \
    --debug
done
