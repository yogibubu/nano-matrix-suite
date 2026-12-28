# Common-vacuum electrostatic PMM including the ground state

Current relaxed-density production protocol: [application version 5](../apoc-relaxed-electrostatic-pmm.v5/README.md). This earlier application is retained for diagnostic replay.

Explicitly approved by the user on 24 December 2026: include S0 with the eight
previously retained excited states. Reuse the same isolated-solute GDV reference
and exact Gaussian-AO electrostatic integrals qualified by
[application version 3](../apoc-exact-electrostatic-pmm.v3/README.md). Preserve its
eight-excited-state comparison and all version-2 Mulliken data.

For normalized spatial singlet amplitudes X, the ground-to-excited element is

`V(0,r) = sqrt(2) sum_ia X(r,ia) <i|V|a>`.

The excited/excited block is the same particle-minus-hole projection as in
version 3. Remove the common ground expectation V00 times the identity from
the whole matrix; its ground diagonal is then zero. The unperturbed reference
energies are zero for S0 followed by the eight original excitation energies.

Rediagonalize the full nine-state matrix with signed couplings and common-
reference state assignment. For each excited target use `omega_r = lambda_r -
lambda_0`, with the perturbed S0 eigenvalue. Merely adding the off-diagonal
couplings while keeping the unperturbed ground zero is forbidden. Analytic
two-state eigenvalue, phase-covariance and constant-potential tests qualify this
subtraction; the public APOC command is tested against an independent gap.

`matrix-apoc pmm --model exact-coulomb --include-ground-state
--molecule molecule.json --reference reference.npz --frames frames.npz
--output result.npz`

Absolute per-frame values remain independent of clusters. This nine-state
application uses a distinct physical cache identity and leaves the eight-state
cache unchanged. New ground couplings are one-electron contractions of the
stored orbitals, not new SCF or excited-state calculations on solvent frames.

Evaluate exact and homogeneous-field dipolar operators using this same retained
space, preserving the original native twelve-control geometries and accurate
anchors. Report the full direct comparison before interpreting a corrected
ensemble mean. This finite-state response is not a self-consistent reoptimization
of the electron density or of the TDDFT kernel in each environment.
