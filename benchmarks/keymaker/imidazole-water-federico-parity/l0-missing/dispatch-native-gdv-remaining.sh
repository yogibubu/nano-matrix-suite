#!/usr/bin/env bash
set -euo pipefail

root=/example/compute-workspace/matrix-keymaker-l0-20260728/native-gdv-jobs
scratch_root=/example/compute-workspace/matrix-native-gdv
gdv=/example/compute-workspace/matrix-keymaker-l0-20260728/scripts/matrix-gdv
maximum_running=4

running_jobs() {
    local count=0
    local directory
    for directory in "$root"/*; do
        if [ -f "$directory/supervisor.log" ] && [ ! -f "$directory/exitcode" ]; then
            count=$((count + 1))
        fi
    done
    printf '%s\n' "$count"
}

launch_job() {
    local label=$1
    local directory="$root/$label"
    local scratch="$scratch_root/$label"
    nohup bash -lc "
        cd '$directory'
        mkdir -p '$scratch'
        export GAUSS_SCRDIR='$scratch'
        '$gdv' gauin.gjf
        code=\$?
        printf '%s\\n' \"\$code\" > exitcode
        if test -f l0.chk && command -v formchk >/dev/null 2>&1; then
            formchk l0.chk l0.fchk > formchk.log 2>&1
        fi
    " > "$directory/supervisor.log" 2>&1 < /dev/null &
    printf '%s %s %s\n' "$(date --iso-8601=seconds)" "$label" "$!" >> "$root/dispatch.log"
}

for label in \
    3w-candidate-002-l0 \
    3w-candidate-003-l0 \
    3w-candidate-004-l0 \
    3w-candidate-005-l0 \
    3w-candidate-006-l0 \
    3w-candidate-007-l0 \
    3w-candidate-008-l0
do
    while [ "$(running_jobs)" -ge "$maximum_running" ]; do
        sleep 20
    done
    launch_job "$label"
done
