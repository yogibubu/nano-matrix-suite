#!/usr/bin/env bash
set -euo pipefail

# Run independent rigid-water MIFUNE trajectories on one physical core each.
# ORACLE has 64 physical cores (SMT2); cores 0-47 are used and 48-63 plus
# their SMT siblings remain completely free.

matrix_root=${MATRIX_ROOT:-/example/compute-workspace/MATRIX}
python_bin=${MATRIX_PYTHON:-/example/compute-workspace/.venvs/zaff-mc/bin/python}
run_root=${MATRIX_MD_RUN_ROOT:-/example/compute-workspace/runs/zaff-cpcm-20260725/pure-water-md/ensemble}
initial_xyz=${MATRIX_MD_INITIAL_XYZ:-/example/compute-workspace/runs/zaff-cpcm-20260725/pure-water-md/initial.xyz}
replica_count=${MATRIX_MD_REPLICAS:-48}
launch_delay_seconds=${MATRIX_MD_LAUNCH_DELAY_SECONDS:-0.25}
production_steps=${MATRIX_MD_PRODUCTION_STEPS:-20000}
equilibration_steps=${MATRIX_MD_EQUILIBRATION_STEPS:-5000}
allow_production_extension=${MATRIX_MD_ALLOW_PRODUCTION_EXTENSION:-0}
allow_production_truncation=${MATRIX_MD_ALLOW_PRODUCTION_TRUNCATION:-0}
allow_equilibration_extension=${MATRIX_MD_ALLOW_EQUILIBRATION_EXTENSION:-0}
allow_reflecting_boundary_upgrade=${MATRIX_MD_ALLOW_REFLECTING_BOUNDARY_UPGRADE:-0}
skip_replicas=${MATRIX_MD_SKIP_REPLICAS:-}

if (( replica_count < 1 || replica_count > 48 )); then
    echo "MATRIX_MD_REPLICAS must lie between 1 and 48" >&2
    exit 2
fi
if (( production_steps < 1 )); then
    echo "MATRIX_MD_PRODUCTION_STEPS must be positive" >&2
    exit 2
fi
if (( equilibration_steps < 1 )); then
    echo "MATRIX_MD_EQUILIBRATION_STEPS must be positive" >&2
    exit 2
fi
mkdir -p "$run_root/logs"
: > "$run_root/pids.tsv"

# A large trajectory is never launched until the exact production evaluator
# has demonstrated FMM selection and acceptable one-force latency.  This
# prevents dozens of replicas from silently entering the quadratic direct
# fallback and provides a progress record before any long calculation.
preflight_log="$run_root/preflight.log"
taskset -c 48 env \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMBA_NUM_THREADS=1 \
    "$python_bin" \
    "$matrix_root/benchmarks/zaff_cpcm/run_tip3p_fb_md.py" \
    "$initial_xyz" \
    --output "$run_root/preflight.npz" \
    --axes 21 20 19 \
    --temperature 298.15 \
    --time-step-fs 1.0 \
    --friction-per-fs 0.001 \
    --equilibration-steps 1 \
    --production-steps 1 \
    --sample-every-steps 1 \
    --report-every-steps 1 \
    --checkpoint-every-steps 1 \
    --maximum-degree 3 \
    --fmm-precision 1e-9 \
    --preflight-only \
    --maximum-preflight-seconds 5.0 \
    --seed 926999 \
    >"$preflight_log" 2>&1

for ((replica = 1; replica <= replica_count; replica++)); do
    if [[ " $skip_replicas " == *" $replica "* ]]; then
        continue
    fi
    core=$((replica - 1))
    label=$(printf "%02d" "$replica")
    output="$run_root/replica-$label.npz"
    log="$run_root/logs/replica-$label.log"
    if [[ -f "$output" ]]; then
        continue
    fi
    resume=()
    if [[ -f "$output.partial" ]]; then
        resume=(--resume)
        if [[ "$allow_production_extension" == "1" ]]; then
            resume+=(--allow-production-extension)
        fi
        if [[ "$allow_production_truncation" == "1" ]]; then
            resume+=(--allow-production-truncation)
        fi
        if [[ "$allow_reflecting_boundary_upgrade" == "1" ]]; then
            resume+=(--allow-reflecting-boundary-upgrade)
        fi
        if [[ "$allow_equilibration_extension" == "1" ]]; then
            resume+=(--allow-equilibration-extension)
        fi
    fi
    taskset -c "$core" env \
        OMP_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 \
        NUMBA_NUM_THREADS=1 \
        "$python_bin" \
        "$matrix_root/benchmarks/zaff_cpcm/run_tip3p_fb_md.py" \
        "$initial_xyz" \
        --output "$output" \
        --axes 21 20 19 \
        --temperature 298.15 \
        --time-step-fs 1.0 \
        --friction-per-fs 0.001 \
        --equilibration-steps "$equilibration_steps" \
        --production-steps "$production_steps" \
        --sample-every-steps 50 \
        --report-every-steps 20 \
        --checkpoint-every-steps 500 \
        --maximum-degree 3 \
        --fmm-precision 1e-9 \
        --seed $((927000 + replica)) \
        "${resume[@]}" \
        >"$log" 2>&1 &
    pid=$!
    printf "%s\t%s\t%s\n" "$label" "$pid" "$core" >> "$run_root/pids.tsv"
    sleep "$launch_delay_seconds"
done

status=0
while IFS=$'\t' read -r label pid core; do
    if ! wait "$pid"; then
        printf "replica %s on core %s failed\n" "$label" "$core" >&2
        status=1
    fi
done < "$run_root/pids.tsv"
exit "$status"
