#!/usr/bin/env bash
set -u

matrix_checkout="/example/compute-workspace/matrix-keymaker-l1-code-20260728"
l0_checkout="/example/compute-workspace/matrix-keymaker-l0-20260728"
l0_jobs="${l0_checkout}/one-link-jobs"
l1_root="/example/compute-workspace/matrix-keymaker-l1-20260728-retry4"
l1_jobs="${l1_root}/one-link-jobs"
basis_file="${matrix_checkout}/packages/matrix-qm/src/matrix_qm/basis_sets/3F12red.gbs"
expected_basis_sha256="82ae7c0786a63b0cc3dad44c54894ff3afc2afcedac6b1afa8177fe9345c499a"

mkdir -p "${l1_jobs}"
actual_basis_sha256="$(sha256sum "${basis_file}" | awk '{print $1}')"
if [ "${actual_basis_sha256}" != "${expected_basis_sha256}" ]; then
  printf '3F12- basis hash mismatch: %s\n' "${actual_basis_sha256}" >&2
  exit 2
fi

export MATRIX_HOME="${matrix_checkout}"
export MATRIX_CONFIG_DIR="${l1_root}/.matrix-config"
cd "${matrix_checkout}" || exit 2
source scripts/matrix_env.sh
matrix-set > "${l1_root}/environment.log" 2>&1

run_one() {
  label="$1"
  l0_job="$2"
  source_dir="${l0_jobs}/${l0_job}"
  target_dir="${l1_jobs}/${label}"
  mkdir -p "${target_dir}"
  cp "${source_dir}/optimized.xyzin" "${target_dir}/input.xyzin"
  cp "${source_dir}/run/optimizer_hessian.json" "${target_dir}/initial_hessian.json"
  printf '%s\n' "${l0_job}" > "${target_dir}/l0-source-job"
  printf '%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${target_dir}/started-utc"
  set +e
  python -m matrix_cli link optimize \
    "${target_dir}/input.xyzin" \
    --run-dir "${target_dir}/run" \
    --optimized-xyzin "${target_dir}/optimized.xyzin" \
    --backend gdv \
    --method revDSDPBEP86D3 \
    --basis 3F12- \
    --basis-file "${basis_file}" \
    --charge 0 \
    --multiplicity 1 \
    --coordinate-kind sonic \
    --initial-hessian "${target_dir}/initial_hessian.json" \
    --gradient-mode analytic \
    --backend-workers 8 \
    --backend-memory-gb 8 \
    --max-steps 50 \
    --convergence normal \
    > "${target_dir}/link.log" 2>&1
  code="$?"
  set -e
  printf '%s\n' "${code}" > "${target_dir}/exitcode"
  printf '%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${target_dir}/finished-utc"
}

worker_one() {
  run_one imidazole-1w-cluster-000-l1 link-20260728T194802Z-33688142
  run_one imidazole-1w-cluster-002-l1 link-20260728T195027Z-2302c91d
  run_one imidazole-1w-cluster-004-l1 link-20260728T200051Z-32ada4f4
  run_one imidazole-2w-cluster-001-l1 link-20260728T200557Z-210f9dd8
  run_one imidazole-3w-cluster-000-l1 link-20260728T201121Z-d7037067
  run_one imidazole-3w-cluster-002-l1 link-20260728T201944Z-ffb81cc9
  run_one imidazole-3w-cluster-004-l1 link-20260728T202748Z-68125611
}

worker_two() {
  run_one imidazole-1w-cluster-001-l1 link-20260728T195027Z-b5315aa8
  run_one imidazole-1w-cluster-003-l1 link-20260728T195240Z-911aa8bb
  run_one imidazole-2w-cluster-000-l1 link-20260728T200327Z-bb99c4b3
  run_one imidazole-2w-cluster-002-l1 link-20260728T200850Z-cbcc8d29
  run_one imidazole-3w-cluster-001-l1 link-20260728T201520Z-0ca61996
  run_one imidazole-3w-cluster-003-l1 link-20260728T202433Z-66b76b2d
}

set -e
worker_one &
worker_one_pid="$!"
worker_two &
worker_two_pid="$!"
printf '%s %s\n' "${worker_one_pid}" "${worker_two_pid}" > "${l1_root}/worker-pids"
wait "${worker_one_pid}"
first_status="$?"
wait "${worker_two_pid}"
second_status="$?"
printf '%s %s\n' "${first_status}" "${second_status}" > "${l1_root}/worker-exitcodes"
printf '%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${l1_root}/finished-utc"
