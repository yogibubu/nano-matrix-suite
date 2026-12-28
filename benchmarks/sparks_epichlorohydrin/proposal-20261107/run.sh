#!/usr/bin/env bash
set -eu
cd /local/scratch/home/enzo/sparks_epichlorohydrin_nr2_20261107
[ "$(hostname -f)" = oracle.sns.it ]
export gdvroot=/home/enzo/gaussian_versions/gdv.j32
set +u
. "$gdvroot/gdv/bsd/gdv.profile"
set -u
export GAUSS_SCRDIR="$PWD/scratch"
mkdir -p "$GAUSS_SCRDIR"
set +e
"$gdvroot/gdv/gdv" < job.gjf > job.log 2>&1
result=$?
set -e
printf '%s\n' "$result" > exit-status.txt
if [ "$result" -eq 0 ]; then
    "$gdvroot/gdv/formchk" job.chk job.fchk > formchk.log 2>&1
fi
