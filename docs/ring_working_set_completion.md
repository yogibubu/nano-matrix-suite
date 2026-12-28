# Ring working sets during finite molecular motion

A complete set at one geometry can lose a molecular direction during motion.
The regression examples retain nine native flap or CHARM rows for 12-crown-4;
it is their reduced *molecular complement* that becomes nearly dependent.
Gaussian then reports a missing internal coordinate. Its final SIGSEGV message
alone does not identify the cause. Preserve complete engine output when diagnosing
such an interruption (`GFORTRAN_UNBUFFERED_ALL=y` for the tested build).

For finite Gaussian optimization, use the public builder option
`build_gicforge_python_model(..., ring_optimization=True)`. It replaces the
locally reduced endocyclic-angle combinations by the complete native valence-angle
complement before the optimization starts. The 12-crown-4 working set then has
81 scalar functions spanning 78 molecular directions. All nine selected flap or
CHARM functions remain unchanged. The ordinary independent local-basis path
remains the default for callers that require exactly the vibrational dimension.

The explicit `prepare_ring_optimization_working_set` operation also accepts an
existing frozen model. It uses the original frozen topology and a row-normalized
rank and condition check. Applying it again to a qualified complete complement
does not change the model.

For checkpoint recovery,
`matrix_smith.ring_working_set.complete_ring_working_set` retains every original
scalar coordinate and completes an unsafe set with distinct endocyclic valence
angles. It consumes the original frozen bond graph and ring list. Connectivity
is never inferred again from a distorted geometry. Ring atoms use zero-based
indices. Repeated rings, reversed ring order and existing single-angle rows do
not create duplicated additions.

```python
from matrix_smith.ring_working_set import complete_ring_working_set

completion = complete_ring_working_set(
    model, last_evaluated_geometry_angstrom,
    rings=frozen_rings,
    topology_bonds=frozen_bonds,
)
```

A safe model is returned unchanged. An augmented set must pass both the specified
rank and condition checks before it is returned. An unsuccessful completion
raises `RingWorkingSetError`; there is no replacement by Cartesian coordinates or
by another ring family. Coordinate terms and the original construction reference
remain unchanged. The result is a redundant set for the engine's full GIC path;
do not reduce it again before transport. Pass the last evaluated Cartesian
geometry explicitly when preparing the continuation input.

The versioned audit includes a SHA-256 identity of atom order, reference and
evaluated geometries, full primitive definitions, coefficients and frozen topology.
It records the policy, spectra and added coordinates. Save this audit with the
input and source identity. The same record is retained in the returned model's
diagnostics and is written by `to_definition(workdir=...)`.

The guard uses analytic derivatives from `matrix_chem` and the shared
`matrix_numerics.singular_spectrum`. Its explicit default policy checks a
row-normalized Wilson matrix, relative rank tolerance `1e-7` and maximum
condition `1000`. Row normalization makes the decision independent of scalar
units and coefficient scaling. Redundant rigid-motion null directions are
excluded through the model's target vibrational rank.

## Verification and reproduction

`tests/fixtures/ring_working_set/macrocycle.json` contains four frozen real
macrocycle cases, including initial definitions, last evaluated geometries,
frozen topology, generating-source identity and original input checksums.
No electronic program is required for the regression suite:

```sh
python -m pytest -q tests/test_smith_ring_working_set.py
```

Run numerical and electronic qualification on dedicated compute hardware.
The tests cover proactive completion and checkpoint recovery at all four observed
degeneracies, public-builder integration, exact preservation of the ring
variables, equivalence with the extra angles in the actual Gaussian continuation
inputs, idempotence, deterministic audits, rigid-motion and atom-order covariance,
coordinate scaling and rejection of malformed or unrecoverable input.

For an interrupted electronic calculation, preserve its original checkpoint and
output. Use a separate continuation directory, the last evaluated geometry,
the saved wavefunction and cached analytic Cartesian Hessian, and the completed
working set. The electronic method and convergence settings remain unchanged.
Count both original and continuation evaluations; report diagnostic replays
separately. Completed calculations and Hessians must be reused.

The full JCC numerical collection supplies the continuation driver, inputs,
outputs and portable checkpoints in `Supplementary_additional_ring_validation.zip`.
The finite-deformation and triangulation records remain independent of this
working-set completion.
