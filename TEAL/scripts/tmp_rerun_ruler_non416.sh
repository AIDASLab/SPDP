#!/usr/bin/env bash
set -euo pipefail

# Re-run hardcoded RULER cases where total_samples was not 416.
# Default is DRY-RUN. Set RUN=1 to execute.

if [[ -z "${SPDP_HOME:-}" ]]; then
  echo "SPDP_HOME is not set. Please export it before running." >&2
  exit 1
fi

RUN="${RUN:-0}"                    # 0: print only, 1: execute
CLEAN_STALE="${CLEAN_STALE:-1}"    # 1: remove old cache/json before rerun

METHOD="wanda"
MODEL="Qwen/Qwen3-32B"
TASKS="ruler"
LIMIT=32
DTYPE="float16"
DEVICE="auto"
MODEL_MAX_LENGTH=131072
MAX_NEW_TOKENS=128

NPROC_DENSE=4
NPROC_SPDP=2
NPROC_DP=2
NPROC_SP=4

BATCH_DENSE=8
BATCH_SPDP=8
BATCH_DP=16
BATCH_SP=32

MASTER_ADDR=127.0.0.1
MASTER_PORT_BASE=29600

DATA_ROOT="${SPDP_HOME}/TEAL/benchmark/ruler_data/data/qwen"
OUTPUT_DIR="${SPDP_HOME}/results"

BASELINE_RUN_NAME="baseline_ruler_tp_qwen3_32b"
BASE_PREFIX="wanda_niah_single_1-niah_single_2-niah_single_3-niah_multikey_1-niah_multikey_2-niah_multikey_3-niah_multivalue-niah_multiquery-vt-cwe-fwe-qa_1-qa_2_qwen3_32b"

# method | run_name | final_s | s1 | seq_len | old_total_samples
CASES=(
  "Dense|${BASELINE_RUN_NAME}|0|0|4096|6500"
  "Dense|${BASELINE_RUN_NAME}|0|0|16384|6500"

  "SPDP|${BASE_PREFIX}_s0.1_s1_0.05_s2_0.0526|0.100|0.050|4096|6500"
  "SPDP|${BASE_PREFIX}_s0.2_s1_0.1_s2_0.1111|0.200|0.100|4096|6500"
  "SPDP|${BASE_PREFIX}_s0.3_s1_0.15_s2_0.1765|0.300|0.150|4096|6500"
  "SPDP|${BASE_PREFIX}_s0.4_s1_0.2_s2_0.25|0.400|0.200|4096|6500"
  "SPDP|${BASE_PREFIX}_s0.5_s1_0.25_s2_0.3333|0.500|0.250|4096|3900"
  "SPDP|${BASE_PREFIX}_s0.6_s1_0.3_s2_0.4286|0.600|0.300|4096|1316"

  "DP-only|${BASE_PREFIX}_dp_s1_0.1|0.100|0.100|4096|6500"
  "DP-only|${BASE_PREFIX}_dp_s1_0.2|0.200|0.200|4096|6500"
  "DP-only|${BASE_PREFIX}_dp_s1_0.3|0.300|0.300|4096|6500"
  "DP-only|${BASE_PREFIX}_dp_s1_0.4|0.400|0.400|4096|6500"
  "DP-only|${BASE_PREFIX}_dp_s1_0.5|0.500|0.500|4096|6500"
  "DP-only|${BASE_PREFIX}_dp_s1_0.6|0.600|0.600|4096|6500"
  "DP-only|${BASE_PREFIX}_dp_s1_0.7|0.700|0.700|4096|3440"
  "DP-only|${BASE_PREFIX}_dp_s1_0.8|0.800|0.800|4096|1664"

  "SP-only|${BASE_PREFIX}_s1_0.1|0.100|0.100|4096|6500"
  "SP-only|${BASE_PREFIX}_s1_0.1|0.100|0.100|8192|6500"
  "SP-only|${BASE_PREFIX}_s1_0.2|0.200|0.200|4096|6500"
  "SP-only|${BASE_PREFIX}_s1_0.2|0.200|0.200|8192|1432"
  "SP-only|${BASE_PREFIX}_s1_0.3|0.300|0.300|4096|6500"
  "SP-only|${BASE_PREFIX}_s1_0.4|0.400|0.400|4096|6500"
  "SP-only|${BASE_PREFIX}_s1_0.5|0.500|0.500|4096|6500"
  "SP-only|${BASE_PREFIX}_s1_0.6|0.600|0.600|4096|6500"
  "SP-only|${BASE_PREFIX}_s1_0.7|0.700|0.700|4096|6500"
  "SP-only|${BASE_PREFIX}_s1_0.8|0.800|0.800|4096|6500"
)

if [[ ! -d "${DATA_ROOT}" ]]; then
  echo "Missing ${DATA_ROOT}." >&2
  echo "Run: bash ${SPDP_HOME}/TEAL/scripts/baseline/generate_ruler_synthetic_dense.sh" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

print_or_run() {
  if [[ "${RUN}" == "1" ]]; then
    "$@"
  else
    printf '[DRY-RUN] '
    printf '%q ' "$@"
    printf '\n'
  fi
}

echo ">>> Output dir: ${OUTPUT_DIR}"
echo ">>> Data root : ${DATA_ROOT}"
echo ">>> LIMIT     : ${LIMIT}"
echo ">>> Cases     : ${#CASES[@]}"
echo ">>> Mode      : $( [[ "${RUN}" == "1" ]] && echo RUN || echo DRY-RUN )"

a=0
for row in "${CASES[@]}"; do
  a=$((a + 1))
  IFS='|' read -r method run_name final_s s1 seq_len old_total <<<"${row}"
  master_port=$((MASTER_PORT_BASE + a - 1))

  echo
  echo ">>> [${a}/${#CASES[@]}] ${method} final_s=${final_s} s1=${s1} seq_len=${seq_len} old_total=${old_total}"

  case "${method}" in
    Dense)
      runner="${SPDP_HOME}/TEAL/benchmark/run_ruler_tp.py"
      nproc="${NPROC_DENSE}"
      batch="${BATCH_DENSE}"
      json_prefix="ruler_dense"
      method_args=(
        --model "${MODEL}"
      )
      log_file="${OUTPUT_DIR}/rerun_dense_${seq_len}.log"
      ;;
    SPDP)
      runner="${SPDP_HOME}/TEAL/benchmark/run_spdp_ruler_tp.py"
      nproc="${NPROC_SPDP}"
      batch="${BATCH_SPDP}"
      json_prefix="spdp_ruler_tp"
      method_args=(
        --final-s "${final_s}"
        --s1 "${s1}"
        --method "${METHOD}"
        --base-model "${MODEL}"
      )
      log_file="${OUTPUT_DIR}/rerun_spdp_f${final_s}_s1_${s1}_len${seq_len}.log"
      ;;
    DP-only)
      runner="${SPDP_HOME}/TEAL/benchmark/run_dp_ruler_tp.py"
      nproc="${NPROC_DP}"
      batch="${BATCH_DP}"
      json_prefix="dp_ruler_tp"
      method_args=(
        --s1 "${s1}"
        --method "${METHOD}"
        --model "${MODEL}"
      )
      log_file="${OUTPUT_DIR}/rerun_dp_s${s1}_len${seq_len}.log"
      ;;
    SP-only)
      runner="${SPDP_HOME}/TEAL/benchmark/run_sp_ruler_tp.py"
      nproc="${NPROC_SP}"
      batch="${BATCH_SP}"
      json_prefix="sp_ruler_dense"
      method_args=(
        --s1 "${s1}"
        --method "${METHOD}"
        --base-model "${MODEL}"
      )
      log_file="${OUTPUT_DIR}/rerun_sp_s${s1}_len${seq_len}.log"
      ;;
    *)
      echo "Unknown method: ${method}" >&2
      exit 1
      ;;
  esac

  pred_dir="${OUTPUT_DIR}/ruler_dense_${run_name}/${seq_len}"
  json_path="${OUTPUT_DIR}/${json_prefix}_${run_name}_${seq_len}.json"

  if [[ "${CLEAN_STALE}" == "1" ]]; then
    echo ">>> Cleaning stale cache: ${pred_dir}"
    print_or_run rm -rf "${pred_dir}"
    echo ">>> Removing old json: ${json_path}"
    print_or_run rm -f "${json_path}"
  fi

  CMD=(
    torchrun
    --nproc-per-node "${nproc}"
    --master-addr "${MASTER_ADDR}"
    --master-port "${master_port}"
    "${runner}"
    "${method_args[@]}"
    --tasks "${TASKS}"
    --batch-size "${batch}"
    --dtype "${DTYPE}"
    --device "${DEVICE}"
    --max-seq-lengths "${seq_len}"
    --model-max-length "${MODEL_MAX_LENGTH}"
    --max-new-tokens "${MAX_NEW_TOKENS}"
    --limit "${LIMIT}"
    --data-root "${DATA_ROOT}"
    --output-dir "${OUTPUT_DIR}"
    --log-file "${log_file}"
    --run-name "${run_name}"
    --no-resume
  )

  if [[ "${method}" == "Dense" ]]; then
    CMD+=(--csv-name "ruler_tp_results.csv")
  fi

  echo ">>> MASTER_PORT=${master_port}"
  print_or_run "${CMD[@]}"
done

echo
+echo ">>> Done."
+echo ">>> If this was DRY-RUN, run with: RUN=1 bash $0"
