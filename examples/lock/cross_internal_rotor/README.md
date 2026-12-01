# Internal-rotor cross example: LOCK, XIAM, and ERHAM

This example uses the official acetone examples distributed through PROSPE.
It downloads the pinned XIAM 2.5E and ERHAM V16g-R3 sources, compiles them in
a temporary directory, runs both external programs, and removes the complete
build tree at exit. Minimal macOS/gfortran portability substitutions are
recorded in the report; no scientific expression is changed.

LOCK then builds a two-coordinate DVR model from the low-order XIAM acetone
constants and solves the independent J blocks with its compiled C++ assembly
kernel. Serial and parallel results must agree before timings are accepted.

```bash
MATRIX_HOME="$PWD" \
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
PYTHONPATH="$PWD/packages/matrix-core/src:$PWD/packages/matrix-numerics/src:$PWD/packages/matrix-dvr/src:$PWD/packages/matrix-qm/src:$PWD/packages/matrix-rovib/src:$PWD/packages/matrix-trinity/src" \
python examples/lock/cross_internal_rotor/run.py \
  --out docs/reports/lock_cross_internal_rotor_20261015.json \
  --workers 4
```

The C++ extension is built automatically by an installed `matrix-rovib`
package. From a source checkout it can be built in place with:

```bash
(cd packages/matrix-rovib && python setup.py build_ext --inplace)
```

## Interpretation and LOCK novelty

XIAM is an internal-axis effective Hamiltonian that exposes barrier parameters
directly. ERHAM fits an effective tunnelling Hamiltonian and normally provides
smaller residuals for difficult high-J data, while its fitted tunnelling
parameters do not directly constitute a torsional potential.

LOCK adds a different capability: it diagonalizes the supplied one- or two-LAM
surface variationally on a DVR grid, contracts coordinate-dependent rotational,
distortion, dipole, and spin tensors, and uses the same states for intensities
and refinement. Independent J and F blocks run concurrently. Positive kinetic
metrics, tensor shapes, hermiticity, symmetry labels, and serial/parallel
equivalence are checked explicitly.

The XIAM-to-LOCK low-order conversion in this example is a transparent model
mapping, not a claim that the two effective Hamiltonians are term-by-term
identical. The exact common rigid limit is checked separately in
`examples/lock/cross_rigid`.
