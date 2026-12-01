#!/bin/bash
set -u
cd /example/compute-workspace/matrix_jobs/sati_s0_basis_20261022_2040
ulimit -v 134217728
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
energy="$1"
maxstates="$2"
printf 'RUNNING\n' > "E${energy}k.status"
/example/compute-workspace/.venvs/matrix/bin/python scripts/solve_quartic_variational.py benchmarks/sati_4pyrone_composite/results/s0_active19_20_22_23_portable_field.npz --output "s0_active19_20_22_23_E${energy}k_levels6000.npz" --energy-cutoff "${energy}000" --shell-cutoff 40 --levels 6000 --maximum-states "$maxstates" --maximum-dense-mib 98304 --workers 8 --real-arithmetic
code=$?
printf '%s\n' "$code" > "E${energy}k.exitcode"
if [ "$code" -eq 0 ]; then printf 'COMPLETE\n'; else printf 'FAILED\n'; fi > "E${energy}k.status"
exit "$code"
