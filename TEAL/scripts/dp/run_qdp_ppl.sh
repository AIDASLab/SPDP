#!/usr/bin/env bash

# Sweep dynamic pruning + quantization PPL over sparsity 0.10–0.80 step 0.05.
# No set -e/pipefail to mirror existing benchmark style.

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set; please export it before running." >&2
fi

TORCH_CUDA_ARCH_LIST="8.0"  # Limit Quanto extension build to A100 (sm_80) and avoid sm_52 __hfma2 failure
export TORCH_CUDA_ARCH_LIST
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

METHOD="wanda"
BITS=4
BASE_MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B (case-insensitive)
OUTPUT_DIR="${SPDP_HOME}/results"

if [[ "${BASE_MODEL,,}" == "meta-llama/llama-2-7b-hf" ]]; then
  BASE_TAG="llama2_7b"
elif [[ "${BASE_MODEL,,}" == "qwen/qwen3-32b" ]]; then
  BASE_TAG="qwen3_32b"
else
  echo "Unsupported BASE_MODEL: ${BASE_MODEL}" >&2
fi

LOG_FILE_BASE="${OUTPUT_DIR}/qdp_ppl_${BASE_TAG}"

S_LIST=()
for s in $(seq 0.10 0.05 0.80); do
  S_LIST+=("${s}")
done

for s in "${S_LIST[@]}"; do
  LOG_FILE="${LOG_FILE_BASE}_${s}.log"
  echo ">>> Running QDP PPL s=${s} (method=${METHOD}, bits=${BITS})"
  python "${SPDP_HOME}/TEAL/quant/run_qdp.py" \
    --s "${s}" \
    --method "${METHOD}" \
    --bits "${BITS}" \
    --base-model "${BASE_MODEL}" \
    --output-dir "${OUTPUT_DIR}" \
    --load-device "cpu" \
    --run-device "cuda" \
    --log-file "${LOG_FILE}"
done
