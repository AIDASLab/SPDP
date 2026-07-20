#!/usr/bin/env bash
# Convert .mtx files to .tcbc (SPDP format) for offline cache creation.
# Usage: ./make_tcbc.sh /path/to/mtx_dir /path/to/tcbc_cache
#
# Environment:
#   FORCE=1  regenerate .tcbc even if it already exists (default: 0)
#   JOBS=0   parallel jobs. 1=sequential, 0=unlimited (like make -j), N=throttled parallel

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# Prefer caller-provided SPDP_KERNEL_HOME; otherwise derive repo-local default.
SPDP_KERNEL_HOME=${SPDP_KERNEL_HOME:-"$(cd "${SCRIPT_DIR}/../.." && pwd)"}
MTX_DIR=${1:-"${SPDP_KERNEL_HOME}/mtx"}
TCBC_DIR=${2:-"${SCRIPT_DIR}/tcbc_cache"}
FORCE=${FORCE:-0}
JOBS=${JOBS:-1}
TOOLS_DIR="${SPDP_KERNEL_HOME}/tools"

if ! [[ "$JOBS" =~ ^[0-9]+$ ]]; then
  echo "[error] JOBS must be 0 (unlimited) or a positive integer: $JOBS"
  exit 1
fi

if [ ! -f "${TOOLS_DIR}/mtx_to_tcbc.py" ]; then
  echo "[error] converter not found: ${TOOLS_DIR}/mtx_to_tcbc.py"
  echo "        check SPDP_KERNEL_HOME: ${SPDP_KERNEL_HOME}"
  exit 1
fi

if [ ! -d "$MTX_DIR" ]; then
  echo "[error] MTX directory not found: $MTX_DIR"
  exit 1
fi

mkdir -p "$TCBC_DIR"

# Collect input files safely even when there is no match.
shopt -s nullglob
mtx_files=("${MTX_DIR}"/*.mtx)
shopt -u nullglob

if [ "${#mtx_files[@]}" -eq 0 ]; then
  echo "[warn] no .mtx files found in: $MTX_DIR"
  exit 0
fi

convert_one() {
  local mtx="$1"
  local name
  local tcbc
  name=$(basename "$mtx" .mtx)
  tcbc="${TCBC_DIR}/${name}.tcbc"

  if [ -f "$tcbc" ] && [ "$FORCE" != "1" ]; then
    echo "[skip] $tcbc exists"
    return 0
  fi

  echo "[convert] $mtx -> $tcbc"
  if ! python3 "${TOOLS_DIR}/mtx_to_tcbc.py" --input "$mtx" --output "$tcbc"; then
    echo "[error] conversion failed: $mtx"
    return 1
  fi
}

fail=0
if [ "$JOBS" -eq 1 ]; then
  # Sequential mode (default).
  for mtx in "${mtx_files[@]}"; do
    if ! convert_one "$mtx"; then
      fail=1
    fi
  done
else
  # Parallel mode:
  # - JOBS=0: launch all conversions immediately.
  # - JOBS=N: keep at most N in-flight jobs via a simple FIFO wait queue.
  pids=()

  if [ "$JOBS" -eq 0 ]; then
    echo "[info] unlimited parallel conversion (JOBS=0)"
    for mtx in "${mtx_files[@]}"; do
      convert_one "$mtx" &
      pids+=("$!")
    done
  else
    echo "[info] parallel conversion with JOBS=$JOBS"
    for mtx in "${mtx_files[@]}"; do
      convert_one "$mtx" &
      pids+=("$!")

      if [ "${#pids[@]}" -ge "$JOBS" ]; then
        # Wait the oldest running job before launching more.
        if ! wait "${pids[0]}"; then
          fail=1
        fi
        pids=("${pids[@]:1}")
      fi
    done
  fi

  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      fail=1
    fi
  done

  if [ "$fail" -ne 0 ]; then
    # Report aggregate failure after all running jobs have been collected.
    # Do not exit non-zero: keep long batch workflows running.
    echo "[warn] one or more conversions failed (continuing without non-zero exit)"
  fi
fi
