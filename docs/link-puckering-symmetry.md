# Ring-path symmetry and stationary seeds

`matrix_smith.puckering_path_symmetry.analyze_puckering_circle` derives the
CP dimension, all indexed envelope seeds, five-ring twist seeds, six-ring
chair/boat/twist-boat seeds, and the operations preserving a selected CP
circle. It uses the existing general CP Fourier matrix and ORACLE's
permutation-inversion operations. It does not infer a molecule's symmetry
from its ring size or exchange distinguishable atoms.

For `q(theta) = Q U (sin(theta), cos(theta))`, each retained operation acts
as `theta -> sigma*theta + delta`. The translation subgroup (including
products of reflections) determines the symmetry-allowed energy period.
Reflection fixed points supply stationary candidates. Geometric landmarks
are seeds, not certified energetic extrema. For N >= 6 other landmarks can
lie outside the selected circle and remain explicitly recorded as such.

`run_gic_scan` automatically writes `ring-path-symmetry.json` and
`ring-path-symmetry.txt`. The input waypoints determine the circle plane.
Noncoplanar waypoints receive no single-circle period assignment. The initial
ORACLE molecular symmetry supplies candidate operations; a relaxed branch
must also be equivariant before its energy period is enforced in a fit.

Cartesian parity can be included through the explicit Hamiltonian declaration
`run_gic_scan(..., parity_invariant=True)`, or CLI `--parity-invariant`.
This is appropriate for the field-free scalar electronic Hamiltonian of
the tetrahydropyran example. It must not be inferred for an arbitrary
external electronic evaluator, fixed environment, or applied field.

After analytic fitting, `fourier_profile_extrema` obtains all isolated
stationary points from the unit-circle roots of the Fourier derivative
polynomial. This avoids manually chosen root brackets. Its classification
uses the one-dimensional second derivative. Full-PES minima and saddles
additionally require a vanishing full gradient and the physical vibrational
Hessian. Dense analytic evaluations require no further electronic samples.

Oracle tests cover symmetry breaking of a five-ring period, indexed six-ring
envelopes, symmetry-fixed candidates, arbitrary CP dimension, roots without
manual brackets, direct Cartesian verification of the group action, and
automatic file generation. Existing constrained-convergence and scan-restart
tests are run alongside these checks.
