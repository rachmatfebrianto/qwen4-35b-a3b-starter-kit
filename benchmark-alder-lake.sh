#!/usr/bin/env bash
# Run the published Alder Lake matrix sequentially, with persistent logs.
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1

mode=${1:-q2}
cooldown=${COOLDOWN_SECONDS:-30}
case "$mode" in
    q2|q4|all) ;;
    *) echo "Usage: bash benchmark-alder-lake.sh [q2|q4|all]" >&2; exit 2 ;;
esac
if [[ ! "$cooldown" =~ ^[0-9]+$ ]]; then
    echo "COOLDOWN_SECONDS must be a non-negative integer." >&2
    exit 2
fi

run_matrix() {
    local passed=0 failed=0
    local threads context
    local comparison_status=0

    run_benchmark() {
        local quant=$1 threads=$2 context=$3 status
        printf '\n=== %s | %s threads | context %s | %s ===\n' \
            "$quant" "$threads" "$context" "$(date -Is)"
        if python3 -u kit.py bench \
            --profile alder-lake-cpu --quant "$quant" \
            --threads "$threads" --context "$context" \
            --port 0 --repeats 3; then
            passed=$((passed + 1))
            echo 'Status: SUCCESS'
        else
            status=$?
            if (( status == 130 || status == 143 )); then
                return "$status"
            fi
            failed=$((failed + 1))
            printf 'Status: FAILED (exit %s)\n' "$status"
        fi
        sleep "$cooldown"
    }

    if [[ "$mode" == q2 || "$mode" == all ]]; then
        for threads in 2 4 6 8 12 16; do
            run_benchmark Q2_K "$threads" 4096 || return $?
        done
        for context in 8192 16384 32768; do
            run_benchmark Q2_K 4 "$context" || return $?
        done
    fi
    if [[ "$mode" == q4 || "$mode" == all ]]; then
        for threads in 2 4 6 8 12 16; do
            run_benchmark Q4_K_M "$threads" 4096 || return $?
        done
    fi

    python3 compare.py results --output comparison-alder-lake.csv || comparison_status=$?
    printf '\n=== BENCHMARK EXECUTION SUMMARY ===\nSuccessful: %s\nFailed: %s\nComparison exit: %s\nFinished: %s\n' \
        "$passed" "$failed" "$comparison_status" "$(date -Is)"
    (( failed == 0 && comparison_status == 0 ))
}

# Preserve the entire batch log; return a nonzero status on failures.
run_matrix 2>&1 | tee "benchmark-alder-lake-${mode}-$(date -u +%Y%m%dT%H%M%SZ).log"
