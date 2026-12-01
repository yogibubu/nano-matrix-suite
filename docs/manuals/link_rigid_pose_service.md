# LINK rigid-pose service

`matrix-link-pose-service` is the geometry-only interface for genetic and
Monte Carlo exploration of non-covalent complexes. It loads a frozen SMITH
definition once and communicates through JSON Lines on standard input and
standard output.

The fast path requires one complete, unit-coefficient `FTRANS` triplet and one
complete, unit-coefficient `FROT` triplet for every movable partner. The common
reference fragment is gauge-fixed. A change to one partner therefore does not
translate or rotate any other partner.

Inside `GeometryEvaluationService`, this compiled pose model is also combined
with compiled acyclic bridge torsions. If the active set contains only rigid
dihedrals and/or complete `FTRANS/FROT` poses, LINK applies the finite torsion
rotations and reconstructs each partner analytically against the possibly
deformed reference frame. A single value-only validation replaces the full
SONIC back-transform; unsupported or coupled coordinates retain the general
fallback.

Native ring-puckering blocks can participate in the same direct realization.
LINK compiles RPCK/U/D blocks once, evaluates only their local Wilson rows for
the predictor, and uses value-only subset evaluations for line-search trials.
It then applies any bridge torsions and rigid fragment poses before a full
value-only certification. The diagnostics report
`DIRECT_RIGID_RING_PUCKERING` for ring-only moves and
`DIRECT_RIGID_RING_SOFT_COORDINATES` for mixed ring, acyclic-torsion, and
intermolecular moves. Coupled or fused-ring cases that disturb inactive stiff
coordinates automatically fall back to the complete SONIC corrector. The
choice is based on the frozen continuous coordinate contract; topology is not
reclassified during exploration.

## Start the persistent worker

```bash
matrix-link-pose-service complex.xyzin --workers 8
```

Each input line is one request and produces one response. The optional `id` is
returned unchanged. A malformed request produces `"ok":false` without
terminating the worker. The worker count applies inside population requests;
an individual request may override it with `"workers":4`.

```json
{"id":1,"op":"describe"}
```

## Absolute SONIC values

`realize_sonic` accepts the complete frozen SONIC vector. Intramolecular values
are ignored by the rigid materializer; the operation is intended for a
pose-only frozen contract or the LINK pose fast path.

```json
{"id":2,"op":"realize_sonic","values":[0.0,0.0,3.1,0.1,-0.2,0.0]}
```

`realize_sonic_batch` accepts a population with shape
`(candidate_count, coordinate_count)` and returns all Cartesian geometries in
one response. The materializer uses vectorized NumPy kernels and partitions
large populations among the configured worker threads while preserving order.
The integrated resident-potential path calls the same vectorized materializer
directly and reuses the requested coordinate vector after an exact direct
realization instead of evaluating all SONIC values a second time.

## Native pose representation

A pose contains the partner-center minus reference-center translation and a
unit quaternion in `(w,x,y,z)` order:

```json
{
  "id":3,
  "op":"realize_pose",
  "poses":[{
    "translation_angstrom":[0.0,0.0,3.1],
    "quaternion_wxyz":[1.0,0.0,0.0,0.0]
  }]
}
```

`mutate_pose` composes a local exponential-map rotation increment with the
stored quaternion. This avoids treating the exponential map as a global
additive chart:

```json
{
  "id":4,
  "op":"mutate_pose",
  "fragment_index":0,
  "poses":[{
    "translation_angstrom":[0.0,0.0,3.1],
    "quaternion_wxyz":[1.0,0.0,0.0,0.0]
  }],
  "translation_increment_angstrom":[0.05,0.0,-0.02],
  "rotation_increment_radian":[0.0,0.08,0.0]
}
```

`realize_pose_batch` and `extract_pose` provide population realization and the
inverse Cartesian-to-pose operation.

## Descriptive hydrogen-bond coordinates

When the external algorithm changes selected SMITH distances, angles or
torsions instead of six pose variables, `realize_constraints` solves only in
the `6 * fragment_count` pose space. It evaluates only the requested Wilson
rows and contracts them with analytic rigid-body generators.

```json
{
  "id":5,
  "op":"realize_constraints",
  "coordinate_indices":[12,13,14],
  "target_values":[1.85,2.90,0.15],
  "max_iterations":20,
  "tolerance":1e-9
}
```

The response includes the realized values, residual, convergence status,
poses, and Cartesian geometry.

`realize_constraints_batch` accepts a matrix of targets and solves its
independent candidates concurrently:

```json
{
  "id":6,
  "op":"realize_constraints_batch",
  "coordinate_indices":[12,13,14],
  "target_values":[[1.85,2.90,0.15],[1.90,2.80,0.10]]
}
```

## Python API

The same operations are available without serialization:

```python
from matrix_link import RigidComplexModel
from matrix_smith import read_gic_definition_from_xyzin

definition = read_gic_definition_from_xyzin("complex.xyzin")
model = RigidComplexModel.from_definition(definition)
poses = model.reference_poses()
poses = model.mutate_pose(
    poses,
    0,
    translation_increment_angstrom=(0.05, 0.0, 0.0),
    rotation_increment_radian=(0.0, 0.1, 0.0),
)
coordinates = model.realize(poses)
population_coordinates = model.realize_sonic_batch(population, workers=8)
```

Use `PESExplorationPolicy.monte_carlo()` when a LINK service also prepares PES
points. It disables pointwise symmetry perception and Cartesian symmetry
projection for independent C1 candidates.

The normal LINK fallback can evaluate independent selected Wilson rows with
`OptimizerSettings(coordinate_parallel_workers=8)`. Keep this value or the
pose-service worker count at one when a surrounding GA/QM scheduler already
uses all available cores, to avoid nested oversubscription.
