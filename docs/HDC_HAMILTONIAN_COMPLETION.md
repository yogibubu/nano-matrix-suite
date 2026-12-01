# Regularized HDC Hamiltonian completion

TRINITY and SATI share one nuclear solver. This is the Hamiltonian completion
derived in the SATI manuscript, **not conventional pair-additive HDCPT2**.
The existing HDCPT2 energy/thermochemistry APIs retain their original meaning.
The default `formulation="normal_form"` treats the signed quartic field in an
order-consistent unitary normal form, not as a globally variational PES.
The full derivation is in [HDC_UNITARY_NORMAL_FORM.md](science/HDC_UNITARY_NORMAL_FORM.md).

## Native commands

```sh
matrix trinity hdcpt2 examples/trinity/hdc/vibrational_hot_bands.json --out vibration.json
matrix sati hdcpt2 examples/trinity/hdc/vibronic_hot_bands.json --out vibronic.json
```

These examples contain synthetic coefficients, not molecular predictions.
The native field uses the same stationary ESALC F/G, complete F3/F4 and G1/G2
transport and modal-basis fingerprints as nonresonant SATI VPT2. Omitting metric
derivatives requires the explicit constant-metric declaration. Public request
schemas are `matrix.trinity.esalc_hdc_request.v1` and
`matrix.sati.esalc_hdc_request.v1`.

## General solver

```python
from matrix_trinity import (
    SAMVPT2Field, solve_sam_hdcpt2, sam_polynomial_operator,
    hdc_transition_spectrum, sam_thermal_populations,
)

field = SAMVPT2Field.from_trinity(native_field, harmonic_state)
solved = solve_sam_hdcpt2(field, maximum_total_quanta=10, workers=2)
mu = sam_polynomial_operator(solved, [
    (mu0, ()),
    (dmu_dq0, (("q", 0),)),
    (d2mu_dq0_squared / 2, (("q", 0), ("q", 0))),
])
populations = sam_thermal_populations(solved, 500.)
hot = hdc_transition_spectrum(
    solved, solved, mu, initial_levels=[0, 1], final_levels=[0, 1, 2, 3],
    initial_populations=populations[:2],
)
```

`q,p` are dimensionless modal operators in the EXACT field gauge. Polynomial
factors retain their declared order. Property coefficients can be complex
scalars, vectors or tensors and include arbitrary supplied Taylor orders.
The solver generates mechanical mixing, not missing electrical derivatives.
Strengths have squared supplied-operator units; no IR/Raman cross-section
prefactor is silently added. Signed level differences include reverse hot-band
transitions and Rayleigh/diagonal elements, so consumers select the appropriate
physical channels explicitly. SATI handles FC/linear HT with the existing
Duschinsky Gaussian engine, including its complex momentum insertions.

Hot-band populations are explicit absolute weights. Subsets are never
renormalized. Native requests may supply `temperature_K` instead of explicit
weights; the full finite-model Boltzmann distribution is computed first and
then restricted to the requested initial levels. Supplying both is rejected. `sam_thermal_populations` normalizes the COMPLETE FINITE model,
not an infinite vibrational partition function. Eigenlevel IDs are ordered by
energy, not automatically identified with harmonic occupations. Degenerate
manifolds should be compared through projectors or summed strengths.

## Numerical construction and resources

For gap `d` and cubic modulus `u`, the pair correction uses the original HDC
mixing weight multiplied by `exp(-4*u*u/d/d)`. The inverse pair spectrum gives
`g=sqrt(s*(d+s))`, evaluated with stable dimensionless ratios. Its phase is the
phase of the original coupling. At exact degeneracy `g=u`; the uniform bound
is `u <= g <= 1.25*u`. The envelope changes the original pair shift first at
sixth order for fixed nonzero gap. No denominator shifts or terms are dropped.

Distinct harmonic-energy eigenspaces are coupled through singular-value maps;
within an exactly degenerate eigenspace the original cubic block is retained.
This preserves covariance under rotations in degenerate spaces and non-Abelian
symmetries of a closed model space. Roundoff-close energies are not snapped.

Complete modal F3/F4/G1/G2 use existing TRINITY canonical oscillator actions and
cached local matrix elements. Exactly disconnected mode components are found
from all nonzero cubic/quartic potential AND kinetic terms. Each component gets
complete excitation shells; their tensor product enforces size consistency.
A global shell across independent components is intentionally not substituted.
The conservative dense-state/memory budget is checked before enumeration and
allocation. Within each component, exact Hamiltonian connectivity blocks use
compiled real/complex LAPACK; BLAS threads are bounded by `workers`. Scalar
harmonic-energy blocks are transformed vectorially, requiring SVD only for
nonzero blocks involving degeneracy. SATI reuses compiled parallel Gaussian
operator kernels and a shared, explicitly budgeted overlap cache. Coefficients
are not pruned to obtain faster timings.

## Signed quartics and convergence

Negative quartic derivatives are valid local perturbative inputs. The default
normal form uses `U=exp(S1) exp(S2)` and a block-diagonal effective D. S1 is
the bounded HDC angular generator of V3; S2 uses
`W=V4+[V3_same,S1]+[V3_cross,S1]/2`. Cubic and effective second-order
self-energies enter D, while exact harmonic manifolds are treated
collectively. The scalar/degenerate SVD prescriptions retain covariance and
phases. This recovers normalized VPT2 through mechanical order two. K2 is an
explicit higher-order resummation, not a fitted force constant. Full details
and proof are in the linked scientific note.

The negative quartic field is NOT globally diagonalized and is NOT rejected
by default. `formulation="quartic_variational"` explicitly selects the older
comparison model. Only that comparison path requires
`allow_unbounded_quartic=True` when an axis proves the bare polynomial is
unbounded. The diagnostic witness remains visible for BOTH formulations;
its existence does not invalidate the local normal form.

`audit_sam_hdc_convergence(coarse, fine, levels=[...])` compares explicitly
selected energy-ordered levels, target-subspace singular overlaps and boundary
weights. It checks matching field hashes and completion parameters and rejects
non-nested bases. Thresholds are user-visible. The normal-form audit measures
support/virtual-neighborhood convergence, not variational exploration of a
negative quartic tail. Passing is a practical finite-model check, not an
infinite-space remainder bound or global PES confinement proof. Truncated
normal forms also have a physical excitation/temperature validity window.

## Quadratic energies and density-of-states use

Wang–Landau needs an energy model, not transition intensities. The existing HDC
thermochemistry route provides effective X parameters. For the completed solver,
`sam_quadratic_energy_model(solved, occupations, levels)` performs a full-rank
quadratic projection on **explicitly assigned** levels and reports residuals:

`E = E0 + sum(nu_i*n_i) + sum(Xii*n_i*(n_i-1)) + sum(i<j, Xij*n_i*n_j)`.

The symmetric returned X matrix uses one off-diagonal coefficient per unordered
pair, not twice that coefficient. Calibration residuals do not certify a
quadratic representation at arbitrary hot states; no implicit assignment is
made inside resonant manifolds. The wavefunction/operator completion instead
serves vibrational/vibronic intensities and hot bands.

## Qualification

`tests/test_matrix_trinity_hdc_hamiltonian.py` covers isolated-pair phases and
limits, extreme gap ratios, degenerate-space covariance, non-Abelian D3
symmetry, independent q/p assembly including G1/G2, tensor separability,
normalized VPT2 asymptotics, closure, TI/TD, thermal detailed balance, identical
surfaces, absorption/emission, native workflows, CLI and fail-closed budgets.

`benchmarks/sati_h2o_ionization_b3lyp/qualify_hdc.py` reuses the existing GDV
water/water-cation fields and harmonic dipole derivatives. No QC job is started.
It saves vibrational and vibronic hot bands and a bounded support sweep.
Both water fields have negative bending quartics. With the unchanged fields,
the new normal form stabilizes the first six levels from support 10 onward;
the final support 16-to-18 subspace audits pass. FC/hot-band amplitudes are
also compared between supports 14 and 16. The former direct quartic
variational comparison is retained and exposes the spurious intruder.
No force constants are clipped, fitted or stabilized. Molecular scope remains
potential-only, with harmonic electrical derivatives (no GDV Coriolis terms
or photoelectron continuum matrix element). These local spectroscopic checks
do not make the parent quartic a globally confining PES.

## Declared semidiagonal quartic model

For medium and large molecules, use complete cubics and the quartics accessible from single-mode Hessian displacements, F_ijkk and index permutations. A dense tensor with the missing four-distinct source-coordinate terms set to zero is an explicit approximate model, selected with `quartic_coverage="semidiagonal_model"`. Bare `semidiagonal` still denotes insufficiently declared input and is rejected. The normal-form result records the approximation. Its second-order limit is the normalized VPT2 expansion of the declared polynomial. Quartic expectation values at second order are retained, but four-distinct contributions to second-order wavefunctions and property amplitudes are omitted.

Apply the truncation in one identified source-coordinate basis. Transform its full tensor thereafter; do not zero generated four-distinct terms in each new basis. Covariance refers to the fixed truncated Hamiltonian, not to the basis-dependent truncation operation. Complete-field input remains supported as a comparison. Input tensor hashes and the model label are both retained so numerically identical tensors with different acquisition meaning are distinguishable.
