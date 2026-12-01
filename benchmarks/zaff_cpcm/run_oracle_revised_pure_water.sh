#!/usr/bin/env bash
set -euo pipefail

if (($# != 1)); then
  echo "usage: $0 OUTPUT_ROOT" >&2
  exit 2
fi

output_root=$1
matrix_root=${MATRIX_ROOT:-/example/compute-workspace/matrix-source}
python_executable=${MATRIX_MC_PYTHON:-/example/compute-workspace/.venvs/zaff-mc/bin/python}
replica_count=${MATRIX_MC_REPLICAS:-64}
physical_cpu_first=${MATRIX_MC_FIRST_CPU:-0}
directory=$output_root/pure-water-ice-annealed
analysis_directory=$output_root/pure-water-ice-analysis
status_log=$output_root/revised-pure-water-status.log

report() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$status_log"
}

while [[ ! -e "$output_root/SEQUENCE_COMPLETE" ]]; do
  report "waiting for uracil-water sequence and analysis"
  sleep 60
done

cd "$matrix_root"
git pull --ff-only origin main >>"$status_log" 2>&1
mkdir -p "$directory"
for replica in $(seq 1 "$replica_count"); do
  tag=$(printf '%02d' "$replica")
  seed=$((815000 + replica))
  cpu=$((physical_cpu_first + replica - 1))
  taskset -c "$cpu" env \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    nohup "$python_executable" benchmarks/zaff_cpcm/run_tip3p_fb_mc.py \
      --output "$directory/replica-$tag.npz" \
      --axes 21 20 19 \
      --initialization ice-ic --initialization-seed 815000 \
      --anneal-temperatures 450 400 350 315 --anneal-sweeps-per-stage 25 \
      --warmup-sweeps 200 --production-sweeps 1200 \
      --sample-every-sweeps 10 --maximum-degree 3 \
      --report-every-sweeps 25 --report-every-moves 25 \
      --checkpoint-every-moves 100 --resume --seed "$seed" \
      >"$directory/replica-$tag.log" 2>&1 </dev/null &
  echo $! >"$directory/replica-$tag.pid"
done
report "revised pure-water launched replicas=$replica_count initialization=ice-ic"

while true; do
  alive=0
  completed=0
  for replica in $(seq 1 "$replica_count"); do
    tag=$(printf '%02d' "$replica")
    if [[ -s "$directory/replica-$tag.npz" ]]; then
      completed=$((completed + 1))
    elif [[ -s "$directory/replica-$tag.pid" ]] \
      && kill -0 "$(cat "$directory/replica-$tag.pid")" 2>/dev/null; then
      alive=$((alive + 1))
    fi
  done
  report "revised pure-water alive=$alive completed=$completed"
  if ((completed == replica_count)); then
    break
  fi
  if ((alive == 0)); then
    report "revised pure-water failed: no live replicas and only $completed outputs"
    exit 1
  fi
  sleep 60
done

mapfile -t archives < <(find "$directory" -maxdepth 1 -name 'replica-*.npz' -print | sort)
mkdir -p "$analysis_directory"
"$python_executable" \
  "$matrix_root/benchmarks/zaff_cpcm/analyze_tip3p_fb_mc.py" \
  "${archives[@]}" --output-directory "$analysis_directory" --stride 1 \
  >"$analysis_directory.log" 2>&1
touch "$output_root/REVISED_PURE_WATER_COMPLETE"
report "revised pure-water analysis complete: $analysis_directory"
