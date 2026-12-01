#!/usr/bin/env bash
set -euo pipefail

if (($# != 2)); then
  echo "usage: $0 PURE_WATER_RUN_DIRECTORY OUTPUT_ROOT" >&2
  exit 2
fi

baseline_directory=$1
output_root=$2
matrix_root=${MATRIX_ROOT:-/example/compute-workspace/matrix-source}
python_executable=${MATRIX_MC_PYTHON:-/example/compute-workspace/.venvs/zaff-mc/bin/python}
replica_count=${MATRIX_MC_REPLICAS:-64}
physical_cpu_first=${MATRIX_MC_FIRST_CPU:-0}
uracil_directory=$output_root/uracil-ice-shell
status_log=$output_root/sequence-status.log

mkdir -p "$output_root"

report() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$status_log"
}

wait_for_replicas() {
  local directory=$1
  local label=$2
  while true; do
    local alive=0
    local completed=0
    local replica
    for replica in $(seq 1 "$replica_count"); do
      local tag
      tag=$(printf '%02d' "$replica")
      if [[ -s "$directory/replica-$tag.npz" ]]; then
        completed=$((completed + 1))
      elif [[ -s "$directory/replica-$tag.pid" ]] \
        && kill -0 "$(cat "$directory/replica-$tag.pid")" 2>/dev/null; then
        alive=$((alive + 1))
      fi
    done
    report "$label alive=$alive completed=$completed"
    if ((completed == replica_count)); then
      return
    fi
    if ((alive == 0)); then
      report "$label failed: no live replicas and only $completed outputs"
      return 1
    fi
    sleep 60
  done
}

analyze_replicas() {
  local directory=$1
  local analysis_directory=$2
  mapfile -t archives < <(find "$directory" -maxdepth 1 -name 'replica-*.npz' -print | sort)
  if ((${#archives[@]} != replica_count)); then
    report "analysis refused: expected $replica_count archives, found ${#archives[@]}"
    return 1
  fi
  "$python_executable" \
    "$matrix_root/benchmarks/zaff_cpcm/analyze_tip3p_fb_mc.py" \
    "${archives[@]}" --output-directory "$analysis_directory" --stride 1 \
    >"$analysis_directory.log" 2>&1
  report "analysis complete: $analysis_directory"
}

wait_for_replicas "$baseline_directory" "pure-water"
if [[ -s "$output_root/pure-water-analysis/summary.json" ]]; then
  report "reusing complete pure-water analysis"
else
  analyze_replicas "$baseline_directory" "$output_root/pure-water-analysis"
fi

cd "$matrix_root"
git pull --ff-only origin main >>"$status_log" 2>&1
mkdir -p "$uracil_directory"
for replica in $(seq 1 "$replica_count"); do
  tag=$(printf '%02d' "$replica")
  seed=$((725000 + replica))
  cpu=$((physical_cpu_first + replica - 1))
  taskset -c "$cpu" env \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    nohup "$python_executable" benchmarks/zaff_cpcm/run_tip3p_fb_mc.py \
      --output "$uracil_directory/replica-$tag.npz" \
      --solute-xyz benchmarks/zaff_cpcm/uracil.xyz \
      --initialization ice-ic --initialization-seed 725000 --padding 18 \
      --anneal-temperatures 450 400 350 315 --anneal-sweeps-per-stage 25 \
      --warmup-sweeps 100 --production-sweeps 600 \
      --sample-every-sweeps 10 --maximum-degree 3 \
      --report-every-sweeps 25 --report-every-moves 25 \
      --checkpoint-every-moves 100 --resume --seed "$seed" \
      >"$uracil_directory/replica-$tag.log" 2>&1 </dev/null &
  echo $! >"$uracil_directory/replica-$tag.pid"
done
report "uracil-water launched replicas=$replica_count initialization=ice-ic"
wait_for_replicas "$uracil_directory" "uracil-water"
analyze_replicas "$uracil_directory" "$output_root/uracil-water-analysis"
touch "$output_root/SEQUENCE_COMPLETE"
report "sequence complete"
