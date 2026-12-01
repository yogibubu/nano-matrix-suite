#!/usr/bin/env bash
set -euo pipefail

l0_root=/example/compute-workspace/matrix-keymaker-l0-20260728/native-gdv-jobs
l1_root=/example/compute-workspace/matrix-keymaker-l0-20260728/native-gdv-l1-jobs
scratch_root=/example/compute-workspace/matrix-native-gdv-l1
gdv=/example/compute-workspace/matrix-keymaker-l0-20260728/scripts/matrix-gdv
maximum_running=4

running_jobs() {
    local count=0
    local directory
    for directory in "$l0_root"/* "$l1_root"/*; do
        if [ -f "$directory/supervisor.log" ] && [ ! -f "$directory/exitcode" ]; then
            count=$((count + 1))
        fi
    done
    printf '%s\n' "$count"
}

launch_job() {
    local label=$1
    local directory="$l1_root/$label"
    local scratch="$scratch_root/$label"
    nohup bash -lc "
        cd '$directory'
        mkdir -p '$scratch'
        export GAUSS_SCRDIR='$scratch'
        '$gdv' gauin.gjf
        code=\$?
        printf '%s\\n' \"\$code\" > exitcode
        if test -f l1.chk && command -v formchk >/dev/null 2>&1; then
            formchk l1.chk l1.fchk > formchk.log 2>&1
        fi
    " > "$directory/supervisor.log" 2>&1 < /dev/null &
    printf '%s %s %s\n' "$(date --iso-8601=seconds)" "$label" "$!" >> "$l1_root/dispatch.log"
}

# Avoid a race with the L0 dispatcher while it is filling newly freed slots.
while pgrep -f '^bash /example/compute-workspace/matrix-keymaker-l0-20260728/native-gdv-jobs/dispatch-native-gdv-remaining.sh$' >/dev/null
do
    sleep 20
done

for label in \
    3w-candidate-002-l1 \
    3w-candidate-003-l1 \
    3w-candidate-001-l1 \
    3w-candidate-005-l1 \
    3w-candidate-006-l1 \
    3w-candidate-008-l1 \
    3w-candidate-007-l1
do
    directory="$l1_root/$label"
    if [ -f "$directory/exitcode" ]; then
        printf '%s %s skipped-exitcode-present\n' "$(date --iso-8601=seconds)" "$label" \
            >> "$l1_root/dispatch.log"
        continue
    fi
    if [ -f "$directory/supervisor.log" ]; then
        printf '%s %s skipped-already-running\n' "$(date --iso-8601=seconds)" "$label" \
            >> "$l1_root/dispatch.log"
        continue
    fi
    while [ "$(running_jobs)" -ge "$maximum_running" ]; do
        sleep 20
    done
    launch_job "$label"
done
