# Rigid-limit cross check: LOCK, WMS-Rot, and SPFIT

This example isolates the common rigid asymmetric-top Hamiltonian. It uses
`A = 10000`, `B = 6000`, and `C = 4000 MHz`, with every distortion and spin
constant set to zero.

The driver performs three independent operations:

1. diagonalizes the rotor with the native LOCK kernel;
2. runs the retained WMS-Rot reference engine and compares every common
   assigned transition;
3. writes an SPFIT deck from the LOCK term values, starts from deliberately
   displaced constants, runs the external SPFIT executable, and checks that
   the three constants and line frequencies are recovered.

The generated SPFIT files live in a temporary directory and are removed when
the process exits.

```bash
MATRIX_HOME="$PWD" \
PYTHONPATH="$PWD/packages/matrix-core/src:$PWD/packages/matrix-numerics/src:$PWD/packages/matrix-dvr/src:$PWD/packages/matrix-qm/src:$PWD/packages/matrix-rovib/src:$PWD/packages/matrix-trinity/src" \
python examples/lock/cross_rigid/run.py \
  --spfit /path/to/spfit \
  --out docs/reports/lock_cross_rigid_20261015.json
```

SPFIT belongs to the CALPGM suite. Its source, documentation, and examples are
distributed by the Cologne Database for Molecular Spectroscopy:
<https://cdms.astro.uni-koeln.de/classic/predictions/pickett/>.

This is a numerical common-limit test. The generated lines are intentionally
noise free, so it does not count as an experimental validation.

## What this establishes for LOCK

The common assigned lines agree with the retained WMS-Rot engine at numerical
precision, while an independent SPFIT least-squares run recovers the same
three constants. This anchors the new implementation to both the former web
engine and the standard effective-Hamiltonian workflow.

LOCK's advantage appears once this limit is left: the same typed model and
compiled diagonalization layer continue into centrifugal distortion, DVR LAM
coordinates, electron and nuclear spin, coordinate-dependent coupling
tensors, intensities, and weighted refinement. No transfer through separate
program-specific parameter files is required. That broader continuity is a
LOCK feature; this rigid test only establishes its zero-coupling baseline.
