# MATRIX spin-flip TDA implementation

## Frozen model boundary

The first model is `SF-TDA-MATRIX-GFN2-R.v1`.  Its reference is the resident,
restricted open-shell MATRIX-GFN2 solution: alpha and beta occupations are
distinct while both channels share one set of spatial orbitals.  The primary
configuration space is alpha-occupied to beta-virtual and therefore has
Delta Ms = -1.  This model name must not be used for an unrestricted or
spin-polarized Hamiltonian; that later model will receive a separate identifier.

The machine-readable scientific contract is
`packages/matrix-gfn2/src/matrix_gfn2/data/sf-tda-contract-v1.json`.  Its SHA-256
fingerprint is checked when loaded, so a change to the reference, excitation
space, response, or gradient semantics is an explicit contract revision.

## Resident data path

`GFN2Calculator.evaluate(..., retain_orbitals=True)` returns an immutable
`GFN2OrbitalState`.  It contains geometry, AO metadata, overlap, converged Fock,
canonical orbitals and energies, separate alpha/beta occupations, multiplicity,
charge, and the converged ground-state energy.  Retaining canonical orbitals is
opt-in and selects the diagonalized SCF path; ordinary energy-gradient calls and
the end-to-end sparse ground-state path retain their existing behavior.

The state is the only production input to the excited-state layer.  External
xTB, xtb4stda, and sTDA files are parity and interoperability targets, not
runtime dependencies.

## Implemented solver foundation

`SpinFlipExcitationSpace` constructs the declared spin-flip channel and rejects
closed-shell or fractionally occupied references.  `SpinFlipTDAOperator` is a
matrix-free symmetric operator.  It requires an explicit response kernel so an
orbital-gap diagonal cannot accidentally be reported as a complete SF-TDA
calculation.  `davidson_sf_tda` computes selected low roots and returns
amplitudes and residual norms.

The eigensolver boundary is shared with the vibrational VCI implementation.
Both the deterministic resident Davidson solver and the vendored DiagLib 2.0.0
Davidson--Liu implementation consume contiguous blocks of trial vectors, and
MATRIX independently recomputes every returned residual.  The native backend
is selected explicitly for standard problems and automatically for generalized
metric problems.  A dimension-only automatic crossover is deliberately not
used: the reproducible factorized-operator benchmark found no timing crossover
through dimension 30,000, so such routing would slow the current SF/VCI kernels.
The benchmark and measured residuals are recorded in
`docs/science/data/iterative-eigensolver-crossover-v1.json`.  DiagLib is pinned
as a source subtree at upstream commit
`31d53631871974e6197c52a2822cd77036d90cc2`, remains under its MPL-2.0 license,
and can be built reproducibly with `python tools/build/build_diaglib.py --test`.
It is an optional accelerator: absence of a native build retains the resident
solver, and never changes energies, selection, or convergence tolerances.

`AtomicTransitionChargeResponse` implements the screened atom-pair response in
factorized matrix-vector form from Lowdin occupied-occupied and virtual-virtual
pair populations.  It never constructs the four-index excitation matrix during
production application.  The atomic hardnesses, hardness scale, and distance
exponent are mandatory: the code contains no guessed default parametrization.
The dense materialization method exists only to certify small-system
matrix-vector parity and symmetry.

The initial comparison profile, `grimme-xtb-sf-stda`, reproduces the settings
selected by `stda -xtb -sf`: `ax = 0.36`, the explicitly selected Coulomb
distance exponent `beta = 3.0`, and the SF screening scale `1.4 ax = 0.504`.
It uses the complete 94-element `setrep` atomic-hardness table.  This is a
reference parametrization, not yet a MATRIX-specific refit.

`SFTDASelectionPolicy` and `select_grimme_spin_flip_configurations` reproduce
the reference configuration selection rather than treating every orbital pair
as equivalent.  The implementation applies the doubled
`(1 + 0.8 ax)` orbital window, evaluates the complete diagonal
`epsilon_a - epsilon_i - (ii|aa)`, orders the primary CSFs stably, screens the
remaining CSFs by their summed second-order coupling to the primary space, and
adds the rejected-CSF PT2 lowering to the primary diagonal.  The selected
operator remains matrix-free through an explicit scatter/gather view.

Every resident root now carries a beta-alpha AO spin-transition density, a
hole-particle difference density, natural transition orbitals and singular
values, dominant configurations, participation ratio, and the SF-sTDA
`<S^2>` diagnostic.  Reference-to-spin-flip electric-dipole oscillator
strengths are explicitly zero in this nonrelativistic spin-pure model; they are
not replaced by spatial pseudo-intensities.  The AO transition density has the
contract expected by APOC, which already owns cross-geometry root following by
transition-density overlap, global one-to-one assignment, overlap margins, and
strict ambiguity rejection.

`write_wfn_xtb` exports the resident basis and restricted open-shell state in
the sequential-unformatted format consumed by `stda`.  This interoperability
path is used for numerical comparison only; the production MATRIX SF-TDA path
does not invoke the external executable.

Interoperability was exercised with the installed `stda` 2.0 reader.  The
qualification corpus covers OH, CN, CH3, triplet CH2, triplet O2, and allyl.
For all six systems the primary, perturbatively included, and total CSF counts
match the external code exactly.  Across 67 printed roots the maximum energy
residual is 1.55e-5 eV, within the external table's five-decimal precision.
The same artifact certifies the literal selected matrix against matrix-free
application, Davidson roots against dense diagonalization, and every returned
eigenvector residual.  It is stored in
`docs/science/data/matrix-sf-tda-parity-v1.json` and regenerated by
`tools/qualification/qualify_sf_tda_parity.py`.  A SiH4 file containing a
real-spherical d shell was expanded to the six Cartesian components and
completed an external sTDA calculation, covering the non-square
spherical-to-Cartesian export path.

Minimal library use is:

```python
from matrix_gfn2 import LibraryCalculator, grimme_xtb_sf_tda

calculator = LibraryCalculator(
    "MATRIX-GFN2", atomic_numbers, positions_bohr,
    charge=0, uhf=1, temperature_kelvin=0.0,
)
calculator.set("retain-orbitals", True)
ground_state = calculator.singlepoint()
ground_state.write_wfn_xtb("wfn.xtb")       # optional reference interoperability
excited = grimme_xtb_sf_tda(
    ground_state.get("orbital-state"), roots=5
)
```

## Frozen-orbital analytic derivative

`frozen_orbital_sf_tda_gradient` differentiates the same selected Hamiltonian
used by the energy calculation while holding the AO MO coefficients and all
discrete active-space/PT decisions fixed.  It includes generalized Rayleigh
derivatives of the orbital energies, the exact Frechet derivative of
`S^(1/2)`, occupied and virtual Lowdin pair populations, the explicit
coordinate derivative of the screened atom-pair interaction, and the complete
derivative of the rejected-CSF PT2 lowering.  Its inputs are analytic AO
overlap and frozen-density Fock derivatives in `(natom, 3, nao, nao)` ordering.

This boundary is intentional.  The frozen derivative contains no hidden SCF
finite difference and no orbital or SCC relaxation.  The latter enter only in
the following coupled-response stage.  `frozen_orbital_selected_matrix`
evaluates the identical fixed-selection functional at a displaced point for
qualification.  Central differences certify both its complete matrix
derivative and all nondegenerate root derivatives; the explicit atom-pair term
also passes translational invariance.  For a degenerate manifold the returned
expectation values follow the supplied transition-density-defined vectors;
`minimum_root_gap_hartree` exposes the degeneracy so APOC can retain the
intended diabatic character.

## Coupled orbital-response derivative

`solve_coupled_orbital_response` now supplies the second analytic layer.  It
solves the linearized generalized SCF equations in the complete canonical
orbital-rotation space, including the overlap/Pulay density contribution and a
caller-supplied linear Fock response to an AO density perturbation.
`relaxed_orbital_sf_tda_gradient` contracts the resulting coefficient, density,
orbital-energy, and total-Fock derivatives into the same fixed-selection
SF-TDA functional.  It therefore includes continuous orbital and SCC response
without differentiating Davidson amplitudes or changing discrete CSF choices.
The implementation rejects unresolved canonical degeneracies rather than
choosing an arbitrary gauge, and certifies both the coupled equations and the
differentiated generalized eigenproblem.

The dense response matrix is intentionally retained as a qualification oracle.
It is certified against independently converged displaced generalized SCF
solutions for both a zero kernel and a nonzero linear density kernel.
`GFN2Calculator.density_response_kernel` now supplies the resident kernel from
the same fixed-geometry operators as the ISCF: shell monopoles and their cubic
term, cumulative atomic multipoles, anisotropic electrostatics/exchange, and
the charge-dependent D4 Fock contribution.  The latter uses the exact analytic
second charge derivative of the D4 energy.  Directional tests certify the
assembled kernel against the nonlinear resident Fock, and an open-shell
coupled-response test agrees with independently reconverged perturbed SCF
solutions.

The coordinate-side contraction is now connected to the pair-packed AO/CN
derivative kernels and the dense forward qualification solve has been replaced
in production by the matrix-free Z-vector contraction.  The same polarized
frozen and adjoint Lagrangians provide the regular interstate numerator and,
away from degeneracy, the nonadiabatic derivative coupling.  At degeneracy the
finite numerator is passed directly to LINK as the second branching-plane
vector.

APOC owns two-state continuity through principal overlaps and an orthogonal
Procrustes alignment.  LINK persists this state-character subspace in an
atomic checkpoint and combines the interstate vector with the energy-gap
gradient in nonredundant SYCART or SONIC coordinates.  The immutable KeyMaker
route is `link-sf-tda-meci.v1`; it fails closed on discontinuous or ambiguous
subspaces and requires simultaneous gap and projected seam-gradient
convergence.  Both the APOC electronic subspace and the LINK quasi-Newton
state are written after every accepted geometry.  A restart is accepted only
when the coordinate chart and exact KeyMaker manifest hash agree.

LINK's MECI driver is backend-agnostic.  FAST_TDA is the resident provider
qualified here, but the same immutable optimizer contract accepts two-state
energies, gradients, state-tracking metadata, and an analytic or explicitly
declared approximate branching direction from an external QM backend.  State
tracking remains owned by APOC and coordinate optimization remains owned by
LINK; neither responsibility is transferred to FAST_TDA.

## Matrix-free two-photon response

`tda_two_photon_response` solves the three shifted response equations
`(A-omega I) X_b = mu_b |0>` directly and contracts the solutions with a
selected target root.  The implementation never forms an inverse or a
three-index excited-state dipole tensor.  Slater--Condon one-body dipoles are
stored as sparse configuration adjacencies.  Their spin-adapted normalization
matches the explicit `std2` convention: the excited--excited contraction
carries a factor `1/2`, while the ground--singlet transition vector carries
`sqrt(2)`.  The localized pair-packed path is
exposed by `linear_scaling_tda_two_photon`.  It fails explicitly at an
unregularized intermediate-state resonance rather than returning a divergent
number.  Resonant response is requested explicitly through a nonnegative
`damping_hartree`: the resolvent uses the causal shift
`A-(omega+i gamma)I`, where `gamma` is the Lorentzian half width at half
maximum and the reported full linewidth is `2 gamma`.  Thus the undamped API
retains its fail-closed behavior while a declared physical linewidth produces
the complex transition tensor and a modulus-squared isotropic two-photon
strength.  The qualification artifact
`docs/science/data/tda-two-photon-qualification-v1.json` certifies the tensor
against a dense resolvent to `5.4e-12` atomic units and records linear storage,
bounded seven-to-eight-step response solves, and an asymptotic wall-time
exponent of `0.89` over 4096--65536 localized configurations.  The same
artifact certifies the damped complex tensor against the complex dense
resolvent below `1e-9`.  At an intermediate-state resonance with a declared
`0.01` hartree half width, the response takes at most 175 iterations and has a
fitted exponent of `0.81` over 2048--32768 configurations.  Its measured
working set grows from 5.6 to 82.2 MiB over that interval, exposing the larger
resonant prefactor without changing the linear storage class.
This electric-dipole implementation applies to same-spin closed-shell TDA
states.  Reference-to-spin-flip electric transition moments remain rigorously
zero in the frozen nonrelativistic model; SF two-photon intensities therefore
remain unavailable until the separately versioned spin--orbit model exists.

`tda_two_photon_directional_derivative` supplies the selected-space response,
and `GFN2Calculator.evaluate_tda_two_photon_gradient` completes the molecular
Cartesian derivative.  The latter connects analytic AO dipole derivatives,
Pulay terms, coupled orbital/SCC response, the fixed-selection TDA matrix, the
projected target-root response, and a global adjoint.  Three physical
responses, three shifted adjoints, and six symmetric root adjoints are reused
for every Cartesian component, fixing the response-solve count at 12 rather
than `21*Natom` directional solves.  No dense inverse is formed.  On water,
the complete tensor gradient agrees
with reconverged central differences within `5e-6` atomic units per bohr, the
isotropic-strength derivative within `1e-8`, and the summed translational
strength gradient within `1e-10`.  The four-molecule timing and residual
artifact is
`docs/science/data/fast-tda-two-photon-gradient-qualification-v1.json`.
LINK consumes the same analytic strength gradient through the immutable
`link-fast-tda-two-photon.v1` protocol and minimizes the negative strength in
a supplied SYCART or SONIC chart.

## Qualification status and next gates

Completed: the atom-resolved response, literal Grimme configuration selection,
matrix-free/dense operator parity, external six-system/67-root parity, AO
transition and difference densities, NTOs, dominant configurations,
participation ratios, spin diagnostics, relaxed analytic gradients and Hessian
actions, analytic interstate derivatives, APOC subspace following, complete
electronic plus optimizer restart, a LINK minimum-energy conical-intersection
workflow, matrix-free off-resonant and damped resonant two-photon response,
its global-adjoint molecular gradient, and a LINK maximum-response workflow.
The MECI corpus now contains
the twisted--pyramidalized and ethylidene-like ethylene intersections and a
methyl-substituted ethylenic intersection in propene.  All retain rank-two
branching planes and converge both declared residuals.  APOC remains the sole
owner of root following.

The consolidated molecular artifact
`docs/science/data/fast-tda-molecular-qualification-v1.json` separates the two
reference classes explicitly.  Six open-shell molecules provide 67 externally
compared SF roots; four molecular derivative cases test analytic gradients,
directional Hessian references, interstate derivatives, and rigid-motion
invariance.  Water and ethylene provide closed-shell molecular two-photon
tests, including translation invariance and rotational covariance of the
complex damped tensor.  The largest molecular directional-gradient residual is
`5.4e-6` hartree per angstrom, the gradient/energy directional-Hessian
cross-check is below `1.5e-3` hartree per bohr squared, and every declared
rigid-motion tolerance passes.  The analytic Hessian action retains its
independent kernel-level finite-difference oracle; an external analytic
nonadiabatic coupling is not available from the Grimme reference program and
is therefore not claimed.

Two-photon observables do have an external comparator.  The immutable KeyMaker
route `fast-tda-two-photon-qualification.v1` evaluates FAST_TDA and three
`std2` routes on the identical saccharin `wfn.xtb`.  Ordinary TDA roots agree
within `4.1e-5` eV, establishing state and kernel parity before optical
properties are compared.  The `std2 -SOS2PA` and `std2 -2PA` values are
reported separately as sTD-DFT sum-over-states and response results because
both options activate the RPA path and its X/Y normalization; they are not
mislabelled as TDA tensor parity.  The FAST_TDA parallel invariant is computed
with exactly the same F/G/H contraction used by `std2`.  On the first five
states, the clean first and third roots give FAST_TDA/SOS parallel-strength
ratios of `1.000` and `1.038`.  The larger root-selective differences are
TDA-versus-sTD-DFT model effects rather than an implementation residual.  This
is checked rather than assumed: the artifact stores the complete absolute
cosine-overlap matrix between the `std2` TDA vectors and the RPA `X+Y` vectors.
The first two roots mix with off-diagonal overlaps of `0.260` and `0.185`, so
the second root is explicitly excluded from a rootwise tensor-parity claim.

The external program is deterministic for repeated one-thread runs, whereas
its two-photon strengths on this reference change substantially when its OpenMP
thread count is changed from one to two or four.  The qualification therefore
freezes `std2`, BLAS, and Accelerate to one thread and records both the binary
checksum and the observed thread sensitivity.  FAST_TDA remains matrix-free
and is not subject to this external-oracle restriction.

The ordered remaining gates are:

1. Compare molecular interstate derivatives against an independent analytic
   implementation when one becomes available; the external sTDA reference
   currently supplies energies but no analytic nonadiabatic coupling.
2. Add spin-orbit-enabled intensities
   where physically applicable; root following itself remains owned by APOC.

Each gate requires unit tests, rotational/translational derivative invariance
where applicable, numerical parity tolerances, and a benchmark artifact before
the next capability is labelled production-ready.
