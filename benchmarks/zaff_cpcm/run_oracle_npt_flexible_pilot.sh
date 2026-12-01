#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
python_bin=${PYTHON_BIN:-/example/compute-workspace/.venvs/zaff-mc/bin/python}
initial_archive=${INITIAL_ARCHIVE:-/example/compute-workspace/runs/zaff-cpcm-20260725/npt-paired-continuation/gamma-71p97/replica-01.npz}
output_root=${OUTPUT_ROOT:-/example/compute-workspace/runs/zaff-cpcm-20260730/npt-flexible-pilot}

mkdir -p "$output_root"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONHASHSEED=0

run_replica() {
  local replica=$1
  local seed=$2
  local cores=$3
  local output="$output_root/replica-${replica}.npz"
  taskset --cpu-list "$cores" "$python_bin" \
    "$repo_root/benchmarks/zaff_cpcm/run_tip3p_fb_npt.py" \
    "$initial_archive" \
    --output "$output" \
    --independent-continuation \
    --surface-tension-millinewton-per-meter 71.97 \
    --steps-per-volume-move 10 \
    --equilibration-volume-moves 300 \
    --production-volume-moves 500 \
    --sample-every-volume-moves 25 \
    --scalar-every-volume-moves 1 \
    --maximum-log-volume-step 0.005 \
    --maximum-log-shape-step 0.002 \
    --shape-move-probability 0.5 \
    --target-volume-acceptance 0.44 \
    --target-shape-acceptance 0.35 \
    --seed "$seed" \
    >"$output_root/replica-${replica}.log" 2>&1
}

run_replica 01 731001 0-15 &
first_pid=$!
printf '%s\n' "$first_pid" >"$output_root/replica-01.pid"
run_replica 02 731002 16-31 &
second_pid=$!
printf '%s\n' "$second_pid" >"$output_root/replica-02.pid"

status=0
wait "$first_pid" || status=$?
wait "$second_pid" || status=$?
printf '%s\n' "$status" >"$output_root/exit-status"
exit "$status"
