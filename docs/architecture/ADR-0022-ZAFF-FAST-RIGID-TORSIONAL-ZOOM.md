# ADR-0022: ZAFF fast rigid-torsional exploration zoom

- Status: accepted
- Date: 2026-07-24

## Context

Initial conformer and intermolecular searches need orders of magnitude more
candidate evaluations than final optimization or frequency analysis. Applying
the complete PIC/SONIC coordinate machinery and polarizable local field to
every early candidate would spend accuracy where it cannot yet affect the
ranking reliably.

## Decision

ZAFF defines an explicit `FAST_RIGID_TORSIONAL` zoom:

- intramolecular bond lengths and valence angles are rigid;
- intramolecular degrees of freedom are soft exocyclic dihedral rotations and
  their torsional Fourier energies; SMITH classifies the central bonds and no
  endocyclic torsion enters the active space;
- each intermolecular partner is a rigid SE(3) body;
- the collective Exp-PE and Gaussian electrostatic fields remain active for
  every pair, without intra/inter or 1-2/1-3/1-4 classes;
- polarization, stretching, bending and general PIC/SONIC back-transformations
  are disabled only at this zoom.

LINK already owns direct finite rotations about acyclic bonds and direct rigid
fragment poses. Candidate Cartesian geometries therefore enter the ARCHITECT
hot loop without a Wilson matrix, coordinate back-transformation or
constraint-correction iteration. The evaluator computes Cartesian dihedrals
and their analytic derivatives directly.

## Derivative and performance contract

Every active term provides analytic energy, gradient and Hessian--vector
products. Numerical differentiation is validation only. Full dense Hessians
are not part of the exploration workload, although a small-system audit may
materialize one from the exact operator.

Candidate batches are embarrassingly parallel and use deterministic worker
maps. Within each candidate, short-range work uses spatial pair lists and
long-range Gaussian electrostatics uses the Laplace FMM above the configured
size threshold. The contract permits vectorized CPU, GPU and distributed
implementations only when they reproduce the float64 reference within declared
tolerances and record backend, worker count, cutoff and FMM precision.

## Promotion

This zoom is a screening model, not a replacement force field. Survivors are
promoted to the complete ZAFF level, where bonds and angles relax, special
coordinates and couplings return, and constrained QEq/SQE polarization is
active. Rankings that change on promotion are retained in the audit rather
than hidden.

## Consequences

- Early exploration avoids general coordinate transformations in its hot loop.
- Polarization is absent only from this explicit zoom.
- The same topology-independent collective field is used at all zoom levels.
- LINK and SENTINEL select the zoom through their shared ARCHITECT batch
  backend; neither tool implements a private force field.
