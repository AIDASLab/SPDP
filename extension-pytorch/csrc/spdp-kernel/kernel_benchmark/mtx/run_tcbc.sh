#!/usr/bin/env bash
# Benchmark prebuilt .tcbc files with spdp_mtx_bench.
# Usage: ./run_tcbc.sh /path/to/tcbc_cache
#
# Offline conversion is handled separately by:
#   ./make_tcbc.sh /path/to/mtx_dir /path/to/tcbc_cache
#
# Environment:
#   N=1 WARMUP=5 BENCH=50
#   CSV_FILE=/path/to/tcbc_mtx_results.csv
#   RESET_CSV=1
#   FAIL_LOG=/path/to/tcbc_mtx_failed_cases.log

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TCBC_DIR=${1:-"${SCRIPT_DIR}/tcbc_cache"}
N=${N:-1}
WARMUP=${WARMUP:-5}
BENCH=${BENCH:-50}
CSV_FILE=${CSV_FILE:-"${SCRIPT_DIR}/tcbc_mtx_results.csv"}
RESET_CSV=${RESET_CSV:-1}
FAIL_LOG=${FAIL_LOG:-"${SCRIPT_DIR}/tcbc_mtx_failed_cases.log"}
WAVES=10
DP_VALUES=(0 10 20 30 40 50 60 70 80 90)

BIN="${SCRIPT_DIR}/../spdp_mtx_bench"
SPDP_LIB_DIR="$(cd "${SCRIPT_DIR}/../../build" && pwd)"
export LD_LIBRARY_PATH="${SPDP_LIB_DIR}:${LD_LIBRARY_PATH:-}"

# --------------------------
# GPU/SM detection logic
# --------------------------
detect_sm_count() {
  local gpu_name compute_cap sm_count
  gpu_name="$( (nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true) | head -n1 | sed 's/^ *//; s/ *$//' )"
  compute_cap="$( (nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits 2>/dev/null || true) | head -n1 | tr -d '[:space:]')"

  sm_count=""
  case "$gpu_name" in
    *"A10G"*) sm_count=80 ;;
    *"L40S"*) sm_count=142 ;;
    *"L40"*) sm_count=142 ;;
  esac

  if ! [[ "$sm_count" =~ ^[0-9]+$ ]] || [ "$sm_count" -le 0 ]; then
    case "$compute_cap" in
      8.9) sm_count=142 ;;  # L40/L40S class
      8.6) sm_count=80  ;;  # A10G class
      *)   sm_count=80  ;;
    esac
    echo "[warn] unknown GPU model for SM lookup (name='${gpu_name:-N/A}', cc='${compute_cap:-N/A}'); fallback SM_COUNT=$sm_count"
  fi
  echo "$sm_count"
}

# --------------------------
# SplitK calculation logic
# --------------------------
compute_splitk() {
  local tcbc="$1"
  local sm_count="$2"
  local waves="$3"
  python3 - "$tcbc" "$sm_count" "$waves" <<'PY'
import struct
import sys
from pathlib import Path

tcbc = Path(sys.argv[1])
sm_count = int(sys.argv[2])
waves = int(sys.argv[3])

with tcbc.open("rb") as f:
    hdr = f.read(64)
if len(hdr) != 64:
    raise SystemExit("invalid tcbc header size")
magic, version, _M, _K, m_pad, k_pad, _num_tiles, _num_vals, _num_bitmap_words = struct.unpack("<4sIQQQQQQQ", hdr)
if magic != b"TCBC" or version != 1:
    raise SystemExit("invalid tcbc format")

m_tiles = (m_pad + 256 - 1) // 256
k_blocks = k_pad // 16
target_cta = sm_count * waves

splitk = (target_cta + m_tiles - 1) // m_tiles
if splitk < 1:
    splitk = 1
if splitk > k_blocks:
    splitk = k_blocks

print(f"{m_tiles} {k_blocks} {splitk}")
PY
}

# --------------------------
# TCBC execution logic
# --------------------------
run_one_case() {
  local tcbc="$1"
  local dp="$2"
  local splitk_info m_tiles k_blocks splitk
  splitk_info="$(compute_splitk "$tcbc" "$SM_COUNT" "$WAVES")"
  read -r m_tiles k_blocks splitk <<<"$splitk_info"

  echo "[bench] $tcbc (dp=$dp m_tiles=$m_tiles k_blocks=$k_blocks splitk=$splitk)"
  if "$BIN" --tcbc "$tcbc" --N "$N" --splitk "$splitk" --dp "$dp" --warmup "$WARMUP" --bench "$BENCH" --csv "$CSV_FILE"; then
    success_count=$((success_count + 1))
  else
    fail_count=$((fail_count + 1))
    echo "[fail] dp=$dp $tcbc" | tee -a "$FAIL_LOG"
  fi
}

if [ "$RESET_CSV" = "1" ]; then
  rm -f "$CSV_FILE"
fi
: > "$FAIL_LOG"
echo "[info] CSV output: $CSV_FILE"
echo "[info] Failure log: $FAIL_LOG"

if [ ! -x "$BIN" ]; then
  echo "[error] benchmark binary not found: $BIN"
  echo "        build with: make -C \"${SCRIPT_DIR}/..\" spdp_mtx_bench"
  exit 1
fi

if [ ! -d "$TCBC_DIR" ]; then
  echo "[error] TCBC directory not found: $TCBC_DIR"
  exit 1
fi

SM_COUNT="$(detect_sm_count)"
echo "[info] SplitK policy: shape-based heuristic (waves=$WAVES, SM_COUNT=$SM_COUNT)"
echo "[info] DP sweep: ${DP_VALUES[*]}"

found=0
total_count=0
success_count=0
fail_count=0

for tcbc in "${TCBC_DIR}"/*.tcbc; do
  [ -e "$tcbc" ] || continue
  found=1
  for dp in "${DP_VALUES[@]}"; do
    total_count=$((total_count + 1))
    run_one_case "$tcbc" "$dp"
  done
done

if [ "$found" -eq 0 ]; then
  echo "[warn] no .tcbc files found in: $TCBC_DIR"
else
  echo "[summary] total=$total_count success=$success_count fail=$fail_count"
  if [ "$fail_count" -gt 0 ]; then
    echo "[summary] failed case list: $FAIL_LOG"
  fi
fi
