#!/bin/bash
CSV_FILE="sputnik_performance_results.csv"
KERNEL_NAME="Sputnik"

case_exists() {
    local m="$1" k="$2" n="$3" sk="$4" s="$5"
    [ -f "$CSV_FILE" ] || return 1

    awk -F, -v m="$m" -v k="$k" -v n="$n" -v sk="$sk" -v s="$s" -v kernel="$KERNEL_NAME" '
        $1==m && $2==k && $3==n && $4==sk && $5==s {
            kname=$6
            gsub(/\r/, "", kname)
            if (kname == kernel) {
                found=1
                exit
            }
        }
        END { exit(found ? 0 : 1) }
    ' "$CSV_FILE"
}

run_count=0
skip_count=0

M=(8192 4096 32000 32000 28672 5120 5120  3584  4096 13824 8192  18944 14336 4096 8192  11008 32000 20480 3584 21504 7168 28672 7168 27648 9216 36864 9216 36864 12288 49152 12288)
K=(29568 4096 5120 8192  8192  5120 13824 20480  11008 5120 8192 3584  4096  14336 28672 4096 4096 3584 18944 7168 7168 7168 28672 9216 9216 9216 36864 12288 12288 12288 49152)
# # Added for more shape (without duplication, mod 64 is not 0)
# Reference : gpt-oss-20B/120B, Phi-2, Qwen, Qwen2.5
# New shape : 29
M+=(2560 2560 2560 2880 2880 3072 3072 3072 4096 4096 4096 4096 5120 5120 8192 8192 8192 8192 8192 10240 13696 14784 32064 32064 51200 51200 151936 152064 152064)
K+=(2560 10240 51200 2880 51200 3072 8192 32064 1024 32000 32064 151936 13696 152064 1024 3072 14784 32000 152064 2560 5120 8192 3072 4096 2560 2880 4096 5120 8192)

# ##
N=(1)
SPLIT_K=(1)
SPARSITY=(0 10 20 30 40 50 60 70 80 90)
if [ ${#M[@]} -ne ${#K[@]} ]; then
    echo "Error: M and K arrays must have the same length."
    exit 1
fi
for ((i=0; i<${#M[@]}; i++)); do
    m=${M[i]}
    k=${K[i]}
    for n in "${N[@]}"; do
        for s in "${SPARSITY[@]}"; do
            for sk in "${SPLIT_K[@]}"; do
                if case_exists "$m" "$k" "$n" "$sk" "$s"; then
                    echo "[SKIP] sputnik: M=$m, K=$k, N=$n, S=$s, SK=$sk"
                    ((skip_count++))
                    continue
                fi
                echo "Running sputnik test case: M=$m, K=$k, N=$n, S=$s, SK=$sk"
                ./spmm_test_sputnik $m $k $n $s $sk
                ((run_count++))
            done
        done
    done
done

echo "sputnik summary: run=$run_count, skipped=$skip_count"
