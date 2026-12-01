# ADR-0015: APOC Native Electronic States and TREXIO Persistence

## Status

Accepted and implemented for the APOC v1 electronic-state contract.

## Decision

APOC owns the backend-independent electronic state. The in-memory contract is
`matrix.apoc.electronic_state.v1`; TREXIO is its persistent exchange format.
The external Molden program is not required for any numerical APOC operation.
The Molden file format remains a temporary import adapter while direct backend
adapters are completed.

The state contains:

- nuclear charges and Cartesian coordinates;
- the AO overlap metric and explicit Gaussian basis indexing;
- one restricted or two spin-resolved MO coefficient, occupation and energy
  blocks;
- AO density and optional Fock matrices;
- ground-state energy and provenance;
- excited-state transition and difference densities, energies, oscillator
  strengths, labels and symmetries.

TREXIO stores the basis, overlap, molecular orbitals, occupations, ground-state
one-body density and state-to-state one-body transition densities. Canonical MO
energies permit reconstruction of the Fock matrix when a backend does not
provide it explicitly.

## Natural orbitals and recanonicalization

For AO density `D` and metric `S`, APOC diagonalizes

```text
S^(1/2) D S^(1/2)
```

and transforms its eigenvectors back with `S^(-1/2)`. The resulting orbitals
are orthonormal in `S`, reproduce `D` and carry the natural occupations.

Recanonicalization diagonalizes the projected Fock matrix only inside groups
of equal occupation. Rotations between unequal occupations are forbidden by
default because they would change the density that defined the natural
orbitals. This makes the operation independent of the code that produced or
will consume the orbitals.

## TD state continuity

Electronic-state identity is not the instantaneous energy index. Given
transition densities `T_A` and `T_B` at consecutive geometries and the cross-AO
overlap `S_AB`, APOC evaluates

```text
Tr[T_A^dagger S_AB T_B S_BA]
```

and normalizes it with the corresponding same-geometry norms. A deterministic
one-to-one maximum-overlap assignment returns the state mapping, phase,
runner-up overlap and margin. The default diagnostics mark overlaps below 0.70
as discontinuous and margins below 0.05 as ambiguous. Optimizers may tighten
these thresholds or reject a step in strict mode.

At different geometries the cross-AO overlap is mandatory. During migration it
can be evaluated from two complete Molden files with PySCF. PySCF and Psi4
adapters already supply the state directly from their in-memory wavefunctions.
Gaussian, ORCA, Molpro and MRCC adapters must supply the same matrices without
changing the tracking algorithm.

The optimizer-facing operation is `follow_excited_state`. In strict mode it
rejects a step when the selected transition-density overlap is below threshold
or when the margin over the second candidate is insufficient. The driver may
then shorten the geometry step or request additional roots; it must never
silently fall back to energy ordering.

## Local reference and initial anchor

The strict continuity decision uses the state at the preceding accepted
geometry. This local reference follows a curved relaxation path without
requiring the endpoint state to retain a large direct overlap with the initial
state. Rejected trial points and finite-difference branches never advance it.

The state selected at the initial geometry is retained separately as a
non-blocking anchor. Each evaluated point records the local overlap and
assignment margin together with the anchor overlap and phase. The anchor is an
audit of cumulative electronic-character change, not an acceptance criterion:
a smooth sequence of unambiguous local matches may legitimately evolve far
from its initial fingerprint. The two-reference record makes that evolution
distinguishable from an abrupt local root switch while preserving the strict
fail-closed gate.

## Boundaries

APOC owns electronic densities, populations, orbital transformations and state
continuity. Orbital/density/ESP rendering will use APOC data but remains a GUI
component. Nuclear normal modes and SONIC displacements remain owned by their
coordinate and vibrational tools.

## Current limitations

- TREXIO transition-density persistence v1 is restricted to a single
  restricted orbital channel; unrestricted ground states are already
  supported.
- The native contract accepts complex arrays, but TREXIO v1 writing currently
  targets real, time-reversal-symmetric calculations.
- Backend-specific TD transition-density extraction is implemented separately
  from the state matching kernel.
