#!/usr/bin/env bash
# Two user-requested GDV jobs; at most 8 threads and 8 GB in aggregate.
set -u
for molecule in h2o h2o_plus; do
  (
    /example/compute-workspace/gaussian_versions/gdv.j32/gdv/gdv "${molecule}.gjf" > "${molecule}.driver.log" 2>&1
    code=$?
    if [ "$code" -eq 0 ] && grep -q 'Normal termination' "${molecule}.log"; then
      /example/compute-workspace/gaussian_versions/gdv.j32/gdv/formchk "${molecule}.chk" "${molecule}.fchk" > "${molecule}.formchk.log" 2>&1
      code=$?
    fi
    printf '%s\n' "$code" > "${molecule}.exit_code"
  ) &
done
wait
