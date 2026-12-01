#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
python_bin=${PYTHON_BIN:-/example/local-workspace/.venvs/matrix/bin/python3}
openmp_prefix=${MATRIX_OPENMP_PREFIX:-/opt/homebrew/Caskroom/miniforge/base/envs/matrix_26}
ane_python_bin=${ANE_PYTHON_BIN:-$python_bin}
output_root=${OUTPUT_ROOT:-/example/local-workspace/runs/matrix-hardware-audit}

mkdir -p "$output_root"
export MATRIX_ENABLE_OPENMP=1
export MATRIX_OPENMP_PREFIX="$openmp_prefix"
export OMP_PROC_BIND=spread
export OMP_PLACES=cores

cd "$repo_root/packages/matrix-mifune"
"$python_bin" setup.py build_ext --inplace \
  >"$output_root/build-openmp.log" 2>&1

cd "$repo_root"
for threads in 24 32; do
  OMP_NUM_THREADS=$threads "$python_bin" \
    benchmarks/mifune/benchmark_native_rigid.py \
    >"$output_root/native-${threads}-threads.json"
done

OMP_NUM_THREADS=24 "$python_bin" \
  benchmarks/zaff_cpcm/benchmark_mifune_gpu.py \
  --device mps --sites 3300 --repeats 5 \
  >"$output_root/gpu-mps-3300.json"

OMP_NUM_THREADS=24 "$ane_python_bin" \
  benchmarks/zaff_cpcm/benchmark_mifune_ane.py \
  --atoms 384 --hidden 512 --repeats 20 \
  >"$output_root/ane-coreml.json"

OMP_NUM_THREADS=24 "$python_bin" -m pytest -q \
  tests/test_matrix_mifune_ane.py \
  tests/test_matrix_mifune_native.py \
  tests/test_matrix_mifune_gpu.py \
  >"$output_root/hardware-tests.log"
