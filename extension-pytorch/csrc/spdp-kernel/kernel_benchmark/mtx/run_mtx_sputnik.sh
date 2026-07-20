#!/usr/bin/env bash
# Benchmark MatrixMarket (.mtx) files with Sputnik (online conversion).
# Usage: ./run_mtx_sputnik.sh /path/to/mtx_dir
#
# Environment:
#   N=1 WARMUP=5 BENCH=50
#   CSV_FILE=/path/to/sputnik_mtx_results.csv
#   RESET_CSV=1
#   FAIL_LOG=/path/to/sputnik_mtx_failed_cases.log

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BIN="${SCRIPT_DIR}/../sputnik_mtx_bench"
MTX_DIR=${1:-"${SCRIPT_DIR}/../../mtx"}
N=${N:-1}
WARMUP=${WARMUP:-5}
BENCH=${BENCH:-50}
CSV_FILE=${CSV_FILE:-"${SCRIPT_DIR}/sputnik_mtx_results.csv"}
RESET_CSV=${RESET_CSV:-1}
FAIL_LOG=${FAIL_LOG:-"${SCRIPT_DIR}/sputnik_mtx_failed_cases.log"}

if [ "$RESET_CSV" = "1" ]; then
  rm -f "$CSV_FILE"
fi
: > "$FAIL_LOG"
echo "[info] CSV output: $CSV_FILE"
echo "[info] Failure log: $FAIL_LOG"

if [ -n "${SPUTNIK_PATH:-}" ] && [ -d "${SPUTNIK_PATH}/build/sputnik" ]; then
  export LD_LIBRARY_PATH="${SPUTNIK_PATH}/build/sputnik:${LD_LIBRARY_PATH:-}"
fi

if [ ! -x "$BIN" ]; then
  echo "[error] benchmark binary not found: $BIN"
  echo "        build with: make -C \"${SCRIPT_DIR}/..\" sputnik_mtx_bench"
  exit 1
fi

if [ ! -d "$MTX_DIR" ]; then
  echo "[error] MTX directory not found: $MTX_DIR"
  exit 1
fi

found=0
total_count=0
success_count=0
fail_count=0
for mtx in "${MTX_DIR}"/*.mtx; do
  [ -e "$mtx" ] || continue
  found=1
  total_count=$((total_count + 1))
  echo "[bench] $mtx"
  if "$BIN" --mtx "$mtx" --N "$N" --warmup "$WARMUP" --bench "$BENCH" --csv "$CSV_FILE"; then
    success_count=$((success_count + 1))
  else
    fail_count=$((fail_count + 1))
    echo "[fail] $mtx" | tee -a "$FAIL_LOG"
  fi
done

if [ "$found" -eq 0 ]; then
  echo "[warn] no .mtx files found in: $MTX_DIR"
else
  echo "[summary] total=$total_count success=$success_count fail=$fail_count"
  if [ "$fail_count" -gt 0 ]; then
    echo "[summary] failed case list: $FAIL_LOG"
  fi
fi
