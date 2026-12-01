# ADR-0036: General LOCK LAM operator algebra

## Status

Accepted.

## Decision

LOCK separates the rovibrational Hamiltonian into two layers.

1. The geometric DVR core contains the coordinate dependent potential,
   kinetic metric, rho coupling and rotational metric supplied by SMITH and
   ORACLE. These fields define the curvilinear kinetic energy and cannot be
   reduced to fitted scalar constants before contraction.
2. Every effective or higher order correction is declared in a versioned
   `matrix.lock.general_lam_operator.v1` manifest. A term is a Fourier product
   over all LAM coordinates, followed by an ordered LAM momentum word and an
   ordered rotational angular momentum word. The engine adds the adjoint of
   the complete tensor product.

The manifest has no molecule names, rotor count assumptions or external
program codes. Repeated terms may reference the same parameter. This expresses
linear combinations, commutators and anticommutators without new solver code.
The coordinate dimension comes from the surface and the three rotational axes
come from the selected Watson representation.

`compile_general_lam_model` translates the manifest into the common
`CompiledOperatorModel`. Dense assembly, matrix free application and exact
parameter derivatives therefore consume the same immutable operator graph.
`solve_lam_rotation` accepts parameter overrides without rebuilding the
manifest. `fit_lam_assigned_spectrum` uses paths of the form
`operator.<parameter>` and the same graph for QM predicates and
Hellmann--Feynman derivatives.

Permutation inversion symmetry remains external to the operator syntax.
ORACLE supplies the finite group action and LOCK checks Hamiltonian invariance
before symmetry block diagonalization. Product torsional sectors are checked
from the coordinate periodicities and declared Fourier harmonics.

## Reproducibility

The normalized manifest is immutable and has a canonical SHA-256 digest.
LOCK writes this digest and the evaluated parameter registry into every
LAM-rotation result. A reproduced calculation therefore identifies both the
operator graph and the numerical coefficients used for the diagonalization.

## Compatibility

Existing RAM, ERHAM, CALPGM and BELGI readers are adapters. They may translate
external parameter conventions into geometric fields and general manifest
terms. Their names and numerical conventions do not enter the production
solver. New operator families are added as data in an adapter manifest unless
they require a genuinely new primitive coordinate or angular momentum
operator.
