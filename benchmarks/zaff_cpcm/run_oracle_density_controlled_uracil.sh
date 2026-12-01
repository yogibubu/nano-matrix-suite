#!/usr/bin/env bash
set -euo pipefail

if (($# != 1)); then
  echo "usage: $0 OUTPUT_ROOT" >&2
  exit 2
fi

output_root=$1
matrix_root=${MATRIX_ROOT:-/example/compute-workspace/MATRIX}
python_executable=${MATRIX_MC_PYTHON:-/example/compute-workspace/.venvs/zaff-mc/bin/python}
replica_count=${MATRIX_MC_REPLICAS:-64}
physical_cpu_first=${MATRIX_MC_FIRST_CPU:-0}
directory=$output_root/uracil-density-controlled
analysis_directory=$output_root/uracil-density-controlled-analysis
status_log=$output_root/uracil-density-controlled-status.log

mkdir -p "$directory"

report() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$status_log"
}

cd "$matrix_root"
git pull --ff-only origin main >>"$status_log" 2>&1
for replica in $(seq 1 "$replica_count"); do
  tag=$(printf '%02d' "$replica")
  seed=$((925000 + replica))
  cpu=$((physical_cpu_first + replica - 1))
  taskset -c "$cpu" env \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    nohup "$python_executable" benchmarks/zaff_cpcm/run_tip3p_fb_mc.py \
      --output "$directory/replica-$tag.npz" \
      --solute-xyz benchmarks/zaff_cpcm/uracil.xyz \
      --initialization ice-ic --initialization-seed 925000 --padding 18 \
      --density-tolerance 0.005 --density-compensation-iterations 8 \
      --anneal-temperatures 500 450 400 350 315 --anneal-sweeps-per-stage 40 \
      --warmup-sweeps 200 --production-sweeps 1200 \
      --sample-every-sweeps 10 --maximum-degree 3 \
      --multiple-try-count 2 --force-bias-fraction 0.35 \
      --collective-fraction 0.10 \
      --state-audit-every-sweeps 5 \
      --maximum-relative-moment-error 1e-10 \
      --report-every-sweeps 20 --report-every-moves 125 \
      --checkpoint-every-moves 1250 --resume --seed "$seed" \
      >>"$directory/replica-$tag.log" 2>&1 </dev/null &
  echo $! >"$directory/replica-$tag.pid"
done
report "launched replicas=$replica_count with density-controlled ellipsoid fill"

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
  report "uracil-water alive=$alive completed=$completed"
  if ((completed == replica_count)); then
    break
  fi
  if ((alive == 0)); then
    report "failed: no live replicas and only $completed outputs"
    exit 1
  fi
  sleep 60
done

mapfile -t archives < <(find "$directory" -maxdepth 1 -name 'replica-*.npz' -print | sort)
mkdir -p "$analysis_directory"
"$python_executable" benchmarks/zaff_cpcm/analyze_tip3p_fb_mc.py \
  "${archives[@]}" --output-directory "$analysis_directory" --stride 1 \
  >"$analysis_directory.log" 2>&1
touch "$output_root/URACIL_DENSITY_CONTROLLED_COMPLETE"
report "analysis complete: $analysis_directory"
