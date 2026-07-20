#!/usr/bin/env bash
# Run the full kernel benchmark suite (SPDP + baselines).
# Build first:  source test_env && bash make_all.sh
set -euo pipefail
cd "$(dirname "$0")"

bash run_spdp_v5_only.sh        # SPDP decode  (spMspV, N == 1)
bash run_all_main_prefill.sh    # SPDP prefill (Tensor-Core SpMM)

bash run_cusparse.sh
bash run_sputnik.sh
bash run_sparta.sh
bash run_flash_llm_only.sh
