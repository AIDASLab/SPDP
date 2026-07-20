#!/bin/bash
CSV_FILE="main_res_prefill.csv"

case_complete_prefill() {
    local m="$1" k="$2" n="$3" sk="$4" sp="$5"
    [ -f "$CSV_FILE" ] || return 1

    awk -F, -v m="$m" -v k="$k" -v n="$n" -v sk="$sk" -v sp="$sp" '
        BEGIN {
            need["cuBLAS"] = 1
            need["Flash-LLM"] = 1
            need["SpInfer"] = 1
            need["SPDP_v3"] = 1
        }
        $1==m && $2==k && $3==n && $4==sk && $5==sp {
            kname=$6
            gsub(/\r/, "", kname)
            seen[kname] = 1
        }
        END {
            for (name in need) {
                if (!(name in seen)) {
                    exit 1
                }
            }
            exit 0
        }
    ' "$CSV_FILE"
}

run_count=0
skip_count=0

M=(8192 4096 32000 32000 28672 5120 5120 3584 4096 13824 8192 18944 14336 4096 8192 11008 32000 20480 3584 21504 7168 28672 7168 27648 9216 36864 9216 36864 12288 49152 12288)
K=(29568 4096 5120 8192 8192 5120 13824 20480 11008 5120 8192 3584 4096 14336 28672 4096 4096 3584 18944 7168 7168 7168 28672 9216 9216 9216 36864 12288 12288 12288 49152)
SPLIT_K=(7 7 3 3 4 5 5 7 7 3 7 7 7 7 7 7 3 6 7 1 3 4 3 7 5 2 5 2 6 3 6)

# Added shape set from run_all_main.sh comments
M+=(2560 2560 2560 2880 2880 3072 3072 3072 4096 4096 4096 4096 5120 5120 8192 8192 8192 8192 8192 10240 13696 14784 32064 32064 51200 51200 151936 152064 152064)
K+=(2560 10240 51200 2880 51200 3072 8192 32064 1024 32000 32064 151936 13696 152064 1024 3072 14784 32000 152064 2560 5120 8192 3072 4096 2560 2880 4096 5120 8192)
for ((j=0; j<29; j++)); do
    SPLIT_K+=(7)
done

N_VALUES=(8 32 128 512 2048)
STATIC_SPARSITY=(0 10 20 30 40 50 60 70 80 90)

if [ ${#M[@]} -ne ${#K[@]} ]; then
    echo "Error: M and K arrays must have the same length."
    exit 1
fi

if [ ${#M[@]} -ne ${#SPLIT_K[@]} ]; then
    echo "Error: M and SK arrays must have the same length."
    exit 1
fi

# Check if --profile is present
PROFILE_MODE=0
for arg in "$@"; do
    if [ "$arg" == "--profile" ]; then
        PROFILE_MODE=1
        break
    fi
done

for ((i=0; i<${#M[@]}; i++)); do
    m=${M[i]}
    k=${K[i]}
    sk=${SPLIT_K[i]}
    for n in "${N_VALUES[@]}"; do
        for ss in "${STATIC_SPARSITY[@]}"; do
            if case_complete_prefill "$m" "$k" "$n" "$sk" "$ss"; then
                echo "[SKIP] prefill: M=$m, K=$k, N=$n, SP=$ss, SK=$sk"
                ((skip_count++))
                continue
            fi
            if [ $PROFILE_MODE -eq 1 ]; then
                ncu -f --import-source 1 --set full --target-processes all \
                    -o "profile_prefill_m${m}_k${k}_n${n}_sp${ss}_sk${sk}" \
                    ./spmm_test_spmm_v3_only $m $k $n $ss 0 $sk
            else
                ./spmm_test_spmm_v3_only $m $k $n $ss 0 $sk
            fi
            ((run_count++))
        done
    done
done

echo "prefill summary: run=$run_count, skipped=$skip_count"

WEBHOOK=https://wh.jandi.com/connect-api/webhook/33161837/14264444166d4642eaff1036899ade43

curl -sS -X POST "$WEBHOOK" \
  -H "Accept: application/vnd.tosslab.jandi-v2+json" \
  -H "Content-Type: application/json" \
  -d '{"body":"End","connectColor":"#00B5AD","connectInfo":[{"title":"End","description":"End"}]}'
