# Joint quadratic frame for two electronic surfaces

## Existing tool ownership

The repository audit covered SMITH coordinate charts, Wilson GF, TRINITY
harmonic/anharmonic and common-basis services, PDVCI product operators and
VPT2-VCI. No existing simultaneous Hessian diagonalizer was found.

| Operation | Existing owner |
| --- | --- |
| Identified nonredundant internal chart, B and metric | SMITH |
| Harmonic eigenproblem and unit conventions | `matrix_gf.harmonic` |
| Two surfaces in one identified chart | `ESALCHarmonicState` |
| HO operator action | `curvilinear_vpt2._apply` |
| Resonance screening, variational polyads, external PT2 | `local_quadratic` |
| Perturbative overlap dressing on both surfaces | `vibronic_common_basis.quadratic_overlap_orders` |
| Coupled/diagonal/harmonic blocks | `mode_blocks`, `effective_mode_blocks` |
| Separable common-coordinate FGR | `factorized_common_coordinate_rate` |
| Contracted variational product operators | PDVCI |
| Propagation/filtering | `quantum_dynamics`, `vibronic_td_rates` |

The added `common_quadratic_modes` module supplies the missing frame optimizer
and an adapter to the existing finite-state quadratic solver. It introduces
no electronic keywords, molecular thresholds or new electronic calculations.

## Definition

Inputs are stable `ESALCHarmonicState` surfaces sharing the same coordinate
identity and units. Separate Cartesian normal-mode arrays at different
geometries must first be transported by the coordinate owner; a polar
projection of their overlap matrix is not an equivalent substitution.

With reference contravariant metric Gref, set L = sqrt(Gref) U and minimize

    sum_s w_s ||offdiag(U.T sqrt(Gref) F_s sqrt(Gref) U)||_F^2

over orthogonal U. The default weights are equal; explicit nonnegative weights
are normalized to sum one. Individual force matrices are not normalized.
The identity, each surface eigenframe and the weighted mean eigenframe are
deterministic starting points. Exact two-coordinate Jacobi minimizations are
cycled to relative objective stagnation or the supplied sweep budget. The
lowest objective is retained together with its history and convergence flag.
This is a stationary multistart solution, not a proof of global optimality.
Exact simultaneous diagonalization generally requires commuting whitened F.

For s = origin + L x, retain each surface's complete transformed data:

    F_x = L.T F_s L
    G_x = inv(L) G_s inv(L).T
    x_s = inv(L) (s_s - origin)
    gradient_x = L.T gradient_s

Thus unequal state metrics remain unequal. The optimization targets potential
off-diagonal terms; it does not promise to minimize kinetic residuals.
Both Hamiltonians share x and the same basis measure. Their overlaps need
no intersurface Duschinsky rotation; the original mixing information remains
in the Hamiltonians and displacements.

## Finite-state PT2/variational connection

```python
from matrix_trinity import joint_quadratic_modes, common_quadratic_model
from matrix_trinity.vibronic_common_basis import quadratic_overlap_orders

frame = joint_quadratic_modes((initial, final))
# occupations and omega_cm are explicit, identical reference HO data.
models = [common_quadratic_model(s, occupations, omega_cm,
          frequency_tolerance_cm=energy_tolerance,
          mixing_weight_tolerance=mixing_tolerance,
          max_polyad_states=block_budget) for s in frame.states]
# Identity overlaps apply to the same ordered HO basis on both surfaces.
orders = quadratic_overlap_orders(models[0], models[1], reference_overlaps)
```

The adapter projects the complete quadratic potential, gradient, equilibrium
displacement and constant metric into the supplied common HO basis. Scalar
energy offsets relative to each expansion point are retained; electronic
expansion-point energies belong in the final-minus-initial electronic gap.
Both q-q and p-p terms, linear terms and diagonal squeezing transitions are
included. The existing solver selects resonances using energy and mixing
tolerances, diagonalizes connected polyads and retains external couplings
through second order. It rejects blocks exceeding the explicit size budget.
Overlap dressing retains the existing checks for induced second-order
resonances. Size alone does not make a resonant coupling perturbative.

The finite basis must be converged independently: PT2 includes only supplied
states. Default projection guard: 512 states. This adapter is a quadratic
qualification path, not a replacement for large contracted/TD engines.

## Qualification and remaining molecular integration

Oracle (`oracle.sns.it`), 26 October 2026: 20 tests passed in 1.16 seconds,
including five new tests and the existing local-quadratic/common-basis suites.
Coverage includes commuting/noncommuting Hessians, an independent exhaustive
2D angular minimum, monotone six-mode sweeps, exact affine potential and
harmonic-spectrum invariance with different metrics, analytic displaced HO
matrix elements, momentum couplings, PT2 error scaling and chart gates.
The runtime reuses the existing campaign dependency overlay; this is not a
qualification of a fresh installation. JUnit evidence accompanies this file.

No new 4-pyrone rate is claimed. The existing frozen molecular calculation is
unchanged. Molecular production still requires transporting the native ZAFF
surfaces/operators into the chosen common chart, retaining the appropriate
kinetic terms, qualifying finite-space truncation and comparing against the
existing harmonic reference. In particular, the existing second-order gauge
transport restricts mixing of nondegenerate modes and cannot silently serve
as an arbitrary common-frame anharmonic transport.

## Two-surface anharmonic VCI in the common frame

`common_mode_vci` now connects the optimized frame to the resident PDVCI
integrals, native-PES projector, sparse variational eigensolver and quadratic
polyad/PT2 machinery. It adds orchestration, not another VCI diagonalizer.

### Construction and units

1. Supply two qualified surfaces in one identified chart, or use
   `common_chart_states_from_harmonic` to recover an **exact initial mass
   chart** from an existing `HarmonicVibronicModel`. The latter preserves a
   nonorthogonal mode map through the final metric J^-1 J^-T; it does not
   create internal coordinates or align molecular structures. Electronic
   energy gaps and electronic property data stay with their original owners.
2. Optimize the joint quadratic objective defined above, retaining both
   metrics, gradients and equilibrium displacements.
3. Instantiate **one** `CommonModeVCI` for both surfaces. Choose positive
   oscillator widths explicitly, or reuse one set of saved contracted modal
   functions. Coordinates are s = origin + L diag(length) q, where
   length_i = HESSIAN_EIGENVALUE_TO_CM / sqrt(CM_PER_HARTREE omega_i).
   Potential callbacks return Hartree in the original chart; product
   coefficients and Hamiltonians use cm^-1; q and p are dimensionless.
4. Construct each Hamiltonian as H_s = A_s + K_s. A_s contains the diagonal
   quadratic Hamiltonian, all displacement/gradient terms, and the supplied
   anharmonic potential. K_s contains the residual mixed quadratic terms

       sum_(i<j) [ kq_s,ij q_i q_j + kp_s,ij p_i p_j ].

   State-specific kinetic mixing is retained, even though the optimization
   objective targets potential mixing. No magnitude pruning is performed.
5. Solve both surfaces in the common modal basis and contract eigenvectors
   directly. An identity metric between identical primitive product functions
   replaces the intersurface Duschinsky overlap transformation. Physical
   mixing has moved into H_s; it has not been discarded.

```python
from matrix_trinity import (joint_quadratic_modes, CommonModeVCI,
                           solve_common_mode_vci, common_vci_transition_orders)
from matrix_pdvci.operators import product_states

frame = joint_quadratic_modes((initial, final))
vci = CommonModeVCI(frame, omega_cm, modal_sizes=modal_sizes)
basis = product_states(vci.modes, use_virtual_space=False,
                       maximum_total_quanta=occupation_budget)
h0 = vci.product_hamiltonian(0, basis, anharmonic_terms=initial_residual_terms,
       correction_coordinate_identity=frame.states[0].coordinate_identity)
h1 = vci.product_hamiltonian(1, basis, anharmonic_terms=final_residual_terms,
       correction_coordinate_identity=frame.states[1].coordinate_identity)
s0 = solve_common_mode_vci(h0, levels=initial_levels,
                          quadratic_treatment='variational')
s1 = solve_common_mode_vci(h1, levels=final_levels,
                          quadratic_treatment='hybrid', selection=thresholds)
lines = common_vci_transition_orders(s0, s1)
```

`product_hamiltonian` accepts existing saved modal products, including native
nonpolynomial function integrals. Additional anharmonic terms must be
**residuals beyond the quadratic potential** in this exact common frame; their
explicit coordinate identity is checked. A field expanded in a different
normal-mode frame cannot be relabelled with the new identity.

`native_hamiltonian` instead accepts a **complete accepted analytic potential**
and the existing native quadrature budgets. It maps every quadrature point
back into the original chart and evaluates that unchanged function. It then
replaces the projector's diagonal reference kinetic energy with the correct
state metric and splits off K_s. The quadratic potential is included exactly
once. This route requires common harmonic modal functions; tensor quadrature
has an explicit point/workspace limit and is intended for bounded active
spaces. It does not solve the exponential full-dimensional integration
problem. A physical chart's domain must be enforced by the potential owner;
no grid point is silently clipped, extrapolated or replaced with a new QM
calculation. All dense values come from the accepted analytic fit.

For both constructors, the default kinetic model is the **constant local
state metric**. Full curvilinear kinetic products can be supplied from PDVCI,
with the same frame identity and without repeating the constant term.
Neither the direct native-PES route nor the coordinate transformation alone
certifies a complete curvilinear Hamiltonian or its integration measure.

### Residual quadratic treatment and transition strengths

- `variational`: diagonalize A_s + K_s in the explicit finite product space.
- `pt2`: solve the anharmonic A_s reference, include diagonal expectations of
  K_s in the reference energies, and dress energies **and eigenvectors** through
  second order in the remaining K_s. A selected resonance is rejected.
- `hybrid`: retain the existing connected variational resonance polyads and
  second-order external dressing. Thresholds are explicit energy/mixing tests;
  unresolved and induced second-order resonances remain errors.

PT2/hybrid currently acquire the complete A_s spectrum in the declared finite
space, with a default 512-state reference budget. This is a bounded spectral
adapter; it is not an implicit scalable all-mode perturbation sum. The existing
large selected PDVCI and matrix-free engines remain separate owners, and this
new adapter does not claim their convergence. The variational path retains the
resident eigensolver's conservative memory/workspace guard.

The transition service includes corrections to **both** electronic-state
wavefunctions. It returns amplitude orders 0/1/2 and strictly order-two
strengths separately from the completed squared amplitude, which contains
higher-order terms. Complex constant/linear FC/HT properties are transported
with the same affine map, with real and imaginary Hermitian parts evaluated
by the resident PDVCI assembler. There is no energy-only PT2 intensity model.
A hash of the common chart, reference widths and saved modal integral tables
prevents contraction between differently prepared bases. Custom modal
functions must truly be one shared set, rather than independently optimized
functions whose labels happen to match.

### MAC-STUDIO qualification, 27 October 2026

See `docs/reports/common_mode_vci_20261027/`. The automated checks cover exact
agreement with the previous quadratic projector, a full native analytic
potential against saved product integrals with unequal metrics, anharmonic
reference PT2 scaling, resonant hybrid/variational agreement, shared-basis
normalization, complex linear properties, coordinate gates and exact recovery
of a nonorthogonal harmonic model. Computation runs on the verified
MAC-STUDIO host; the laptop edits and transfers files only.

The molecular qualification uses preserved revDSD S0/T1 4-pyrone checkpoints,
with all 27 modes in the optimized frame. It compares invariant harmonic
frequencies and the exact harmonic 0-0 strength, then independently compares
the direct variational and selected-polyad routes in declared finite VCI
spaces. No molecular anharmonic convergence or new FGR rate follows from
these harmonic finite-space checks. Transporting and converging the frozen
ZAFF surfaces in the new frame remains the next production stage.

## Matched harmonic selection before adding anharmonicity

The first molecular qualification is a harmonic comparison at identical input,
not a timing claim based on a 28-state low-energy projection. The general
`common_quadratic_correlation` service accepts both F/G operators in the common
chart and evaluates their exact Gaussian limit. The initial covariance is
obtained from its own full F/G; only one Hamiltonian is spectrally factorized
at a time. It constructs no intersurface mode map. The resident Bargmann
number-trace owner performs the correlation and the shared TD owner performs
FGR. This is the infinite quadratic-space limit, not a finite dressed-VCI test.

`retain_common_quadratic_pairs` applies an explicit pair mask independently to
any supplied state. A pair retains its q-q and p-p coefficients together;
diagonal terms, expansion points and electronic reference energies are
preserved. Translated linear/scalar coefficients are recomputed, preventing
artificial changes of the minima when an off-diagonal term is removed.

Screening is explicitly **state dependent**. For local diagonal quadratic
frequencies omega_i, rescale q_i by (B_ii/A_ii)^(1/4), then form the exchange
and pair-creation couplings (A'_ij+B'_ij)/2 and (A'_ij-B'_ij)/2. Occupation
factors are bounded in a declared domain and the existing `local_quadratic`
owner supplies exact two-level energy-shift and mixing tests. For 4-pyrone:

- S0: accepting excitation domain through available energy + eight Gaussian
  standard deviations (26110.90 cm^-1 for this matched benchmark).
- T1: the ground-state source **and its first virtual two-quantum shell**.
  Screening exchange only on the vacuum misses virtual-state resonances.
- Conservative tolerances: two-level shift 1 cm^-1 OR mixing weight 0.01.
  A 0.001 cm^-1 coefficient floor applies only to screening; the residual
  response includes the full matrices, including coefficients below that floor.

This yields 67 variational mode pairs on S0 and 28 on T1. The other significant
pairs (30/70) are perturbative; these counts refer to pairs of coordinates,
not to numbers of many-body polyad states or independent scalar tensor entries.
`quadratic-pairs.csv` records every one of the 351 possible pairs on each state,
its class and both coefficients, including entries below the screening floor.

The harmonic dressing benchmark retains each state's selected terms exactly
and expands the residual quadratic response to second order on **both** states.
It obtains this response from symmetric exact-Gaussian parameter points, with
explicit h/h/2 checks. These response parameters do not acquire QM data or
force-field derivatives. Mixed source/acceptor response is retained. This is
an observable benchmark of the harmonic dressing; it does not label its three
Gaussian evaluations as the execution cost of an optimized finite PDVCI.
The variational/polyad and external-wavefunction owners remain unchanged.

On verified MAC-STUDIO (one BLAS thread, 16385 times at 0.125 fs, SOC 46.6 cm^-1,
Gaussian FWHM 50 cm^-1), the identical zero-energy Fourier grid gives:

| Harmonic treatment | S0/T1 variational mode pairs | FGR / s^-1 | FGR error | Spectral L1 error |
| --- | --- | --- | --- | --- |
| Standard full Duschinsky | reference | 26642461.9214 | reference | reference |
| Common quadratic, all terms exact | all | 26642461.9208 | 2.6e-11 relative | numerical precision |
| Conservative dressed response | 67 / 28 | 26631483.9564 | 0.0412% | 0.0576% |
| More compact state-dependent response | 52 / 28 | 26724273.3679 | 0.3071% | 0.0818% |
| Weaker response selection | 52 / 13 | 26592999.3198 | 0.1857% | 1.5509% |

Thus FGR alone would accept the last selection at a 1% tolerance, but its
spectrum fails the same tolerance. The 67/28 selection meets 0.1% on both
observables; 52/28 meets 1%. Neither is asserted to be a global minimum number
of pairs. Different tolerances require a new observable check, not transferring
one state's pair count to the other. The h=1/16 to h=1/32 change in conservative
FGR is 1.27e-6 relative to the reference, below its residual-model discrepancy.

The complete direct common quadratic correlation takes 2.59 s versus 2.78 s
for the standard correlation on this host. The conservative second-order
response takes 5.85 s because it evaluates three parameter points. These are
harmonic-kernel timings: they do **not** establish an anharmonic speedup.

The legacy carrier-shifted FFT grid with linear interpolation reproduces the
previous harmonic value 26795895.2908 s^-1 using identical physical input.
The roughly 0.58% difference from the matched zero-energy-bin benchmark is a
Fourier sampling convention, not a change of field or a Duschinsky discrepancy.
The matched comparison uses the same grid/zero-energy sampling for both codes.

Evidence, raw correlations, input hashes, per-state pair table and the spectrum
comparison are in `docs/reports/common_mode_fgr_20261027/`. Forty-five focused
and regression tests passed on MAC-STUDIO. Native ZAFF hierarchy/VSCF scans
are a separate subsequent stage and do not yet supply an anharmonic FGR rate.


## Decision gate: competitiveness against standard Duschinsky

The common-mode formulation is a candidate, not a presumed replacement for
standard Duschinsky. Compare the complete paths on the same verified remote
host, with identical frozen potential fields, electronic gap, SOC,
broadening, source ensemble, spectral grid and requested observable tolerance.
A coordinate change generally redistributes anharmonic couplings: removing the
intersurface overlap transformation does not guarantee a sparser Hamiltonian.

Record separately and in total:

1. Preparation: common-frame optimization, native-potential evaluation,
   modal construction, operator contraction and coupling selection.
2. Solution: variational spaces on each surface, perturbative dressing,
   convergence iterations and correlation/spectrum/FGR evaluation.
3. Resources: wall time, CPU time, thread count, peak resident memory,
   checkpoint size and reusable-cache size. Report cold preparation and warm
   reuse independently; include all failed or repeated convergence work in the
   campaign cost, while separating diagnostic development from production.
4. Accuracy: spectral L1 difference, resolved band positions/intensities,
   FGR difference and statistical uncertainty, plus basis, active-mode and
   perturbative-order convergence on each surface. Compare at matched accuracy,
   not merely at equal modal counts. The harmonic 0.1% benchmark does not
   establish the anharmonic model error.

Begin with the same three-mode and five-mode physical anharmonic Hamiltonians
used by the standard route, expressed in either coordinate system without
reselecting or truncating their transformed potential terms. If the new route
adds modes or changes the potential approximation, label this a different-model
calculation and provide a separate matched comparison. Check the full native
potential against any reduced representation before using it for rates.

Prefer the common route only when its complete cost or attainable converged
space improves at the requested accuracy. Otherwise retain the standard route;
report any advantage limited to preparation reuse or particular coupling
patterns as such. Current measured evidence is restricted to the harmonic
kernels: 2.59 s common exact versus 2.78 s standard, while the three-evaluation
perturbative-response diagnostic costs 5.85 s. No anharmonic competitiveness
claim is supported yet.

### Full native modal contraction after the pair-truncation failure

The all-pair n-mode truncation of the accepted native potential fails its
full-function check: S0 accumulates essentially all boundary probability and
T1 does not reach the VSCF fixed point. It is rejected. This does not invalidate
the original ZAFF function; its collective regularization cannot simply be
truncated with the pair expansion.

The general GF VSCF owner now accepts an extra full-dimensional residual
mean-field callback. For H = sum(h_i) + R, supply E[R | q_i] for each mode and
E[R]. Subtract (N-1) E[R] from the sum of modal eigenvalues. Explicit pair
increments, if supplied separately, must be excluded from R. Any subsequent
VCI must retain R minus its modal mean fields as well as the corresponding
constant: pair residual tables alone do not represent this full operator.

`matrix_gf.sampled_mean_field` contracts cached values of the complete analytic
R using fixed scrambled product-proposal samples and normalized importance
weights. It reports effective sample sizes and rejects inadequate coverage.
SCF convergence on one cache certifies only a fixed point of that approximate
quadrature. Qualification additionally requires sample-size and independent
replica comparisons, boundary checks, and direct independent expectations of
the unchanged full potential. State-specific modal functions use the same DVR
axes; they must be transported to one shared modal span or explicitly
contracted with their one-dimensional overlaps before comparing VCI states.

The first Oracle probe uses 31 interior DVR points on [-6,6] in every common
coordinate, 256 proposal samples, and 214528 analytic potential evaluations
per state. S0/T1 fixed points converge in 14.39/8.16 s including preparation,
with boundary probabilities 3.8e-11/1.2e-7. Independent full-potential trial
energies disagree with the sampled SCF energy by approximately 248/57 cm^-1;
therefore this initial quadrature is **not qualified**. Larger, independent
sample caches are required before use in VCI. These are modal preparation
timings, not complete vibronic/FGR timings or evidence of a speedup over the
standard anharmonic route. No new electronic points were acquired.

Five focused tests validate full three-mode contraction against exact discrete
integration, the double-counting formula, equivalence with the existing pair
owner, and coverage/resource/type guards. Together with twelve existing
tabulated-VSCF regression tests, all seventeen pass on Oracle.

Conditional importance estimates have different random scalar offsets. The
sampled callback aligns each conditional field's density expectation to the
single total residual estimator. This changes only modal energy zeros, not
modal functions or excitation gaps, and enforces consistent double counting.
It does not remove sampling bias or qualify the nuclear Hamiltonian. The raw
pre-alignment probe above is retained as diagnostic provenance; subsequent
`-aligned` reports use this scalar convention and reuse the same potential
caches without acquiring any additional values.

### Bounded native preparation qualification campaign

The 1024-sample, 31-point calculation takes 38.85 s (S0) and 19.45 s (T1),
including cold potential-table acquisition. Reusing those immutable tables
reduces the aligned-modal solve plus independent energy check to 4.82/3.99 s.
An independent 1024-sample replica changes fundamentals by up to 14.45/12.62
cm^-1; the first five excitation levels differ by up to 58.39/46.67 cm^-1.
This quadrature is not accepted for final VCI/FGR observables.

The 63-point check takes 75.23/37.36 s including acquisition. Minimum squared
one-mode ground-function overlaps with the 31-point calculation are
0.999975/0.999907; maximum fundamental changes are 6.28/3.73 cm^-1. Sampling
and DVR discretization both change in this comparison, so these differences
cannot be attributed solely to grid error. The potential function is unchanged.

`subtract_pair_controls` provides a general algebraic control-variate split of
already acquired conditional tables. Removed pair terms are integrated exactly
by the existing pair-VSCF owner; the complete higher-mode remainder is retained
in the sampled callback. No two-mode potential approximation is introduced.
A discrete three-mode regression confirms identical functions, excitation gaps
and total energy before/after this split. Modal energy zeros can differ because
full conditionals include constant expectations of pairs not involving that
mode. All eighteen focused/regression tests pass on Oracle.

For this molecule, the pair controls do not resolve the replica sensitivity:
comparison against the plain reference gives fundamental changes as large as
20.65 cm^-1 on S0 and 15.29 cm^-1 on T1. This option remains a tested general
capability, but it is not selected as a qualified molecular production default.
Do not equate rapid fixed-point convergence or localized modals with converged
anharmonic spectra/rates. No new anharmonic FGR or anharmonic speed advantage
has been established by this preparation campaign. Complete acquisition caches
remain on Oracle for reuse; reports, modal checkpoints and comparison tables
are retained with this protocol.

## Radiative and nonradiative Sn -> S0 decay in shared VCI

The same two-surface VCI eigensystems now support both decay channels in the
TRINITY general tools. Supply the Sn emitter as `initial`, the S0 acceptor as
`final`, and the electronic reference gap as E(S0)-E(Sn). Vibrational energies
must be measured from the matching electronic reference origins. Initial
populations are explicit normalized finite-state populations; neither a spin
average nor a thermal partition completion is inferred.

- `common_vci_radiative_emission_rate`: three Cartesian electric-dipole
  operators in atomic units, including their FC constants and HT position
  dependence. It reuses `EINSTEIN_A_FACTOR` and sums exact positive-photon line
  contributions proportional to (Ei-Ef-gap)^3. A broadened spectral cubic
  moment is not used. The reported inverse rate is the radiative lifetime,
  not the total lifetime including internal conversion or other channels.
- `common_vci_nonradiative_rate`: the existing constant energy-coupling API is
  preserved. Alternatively, supply `coupling_operators_hartree` with complete
  nuclear transition-energy operators, enabling internal conversion. TI sums
  the same Gaussian-broadened finite lines whose correlation feeds the existing
  TD FGR owner. The Gaussian linewidth remains an explicit model input.

Constant, position and momentum terms in one operator interfere coherently.
Separate operators are incoherent channels, with optional explicit nonnegative
weights that are never normalized by the engine. Three Cartesian dipoles are
summed as components of the isotropic vacuum electric-dipole strength, not as
three electronic final states. Strict order-two dressed strengths and completed
squared amplitudes retain their existing separate definitions.

`CommonModeVCI.linear_properties` transports all coefficients with the same
map s = origin + L q. Position gradients transform as g_q = g_s L, whereas
momentum coefficients transform as c_q = c_s L^(-T), with p=-i derivative in
the declared chart. This permits the momentum part of a supplied nonadiabatic
operator without substituting a scalar SOC for singlet internal conversion.
The caller must supply the complete chosen nonadiabatic operator, including
any required scalar derivative term and its units, gauge and coordinate
convention. An incomplete derivative-coupling vector is not automatically
completed. No new electronic calculations or keywords are introduced.

For example, construct dipole operators from the electronic transition dipole
and its gradients using `model.linear_properties(mu_au, dmu_au, reference)`;
pass these to the radiative owner. Construct internal-conversion energy
operators with the same function and its optional
`momentum_coefficients_original` argument, then pass those as
`coupling_operators_hartree` to the existing nonradiative owner. These are
separate electronic inputs for each Sn/S0 pair. This extension does not claim
that molecular Sn dipoles or nonadiabatic couplings have already been acquired.

Qualification covers analytic FC/HT Einstein sums, exclusion of nonpositive
photon energies, momentum coordinate transport, coherent q/p cancellation,
constant-operator equivalence to the Condon API, explicit channel weights and
TI/TD agreement for a resolvable finite internal-conversion model. Convergence
of the selected finite VCI space, its rate-weighted tail and the radiative
energy-cubed moment remain independent requirements.

### Native projector acceleration used in the qualification

`build_native_modal_hamiltonian(..., projection_method='tensor')` reuses the
existing `NativeTensorQuadratureOperator` to materialize the same finite
Galerkin matrix by modal contractions. Nodes, weights, residual values, basis
and exact harmonic reference are unchanged. No low-rank potential fit or
matrix-element pruning is applied. The previous dense projector remains the
default and provides a regression reference. A nonpolynomial coupled test
agrees to 2e-11 cm^-1 absolute matrix tolerance (1e-12 relative).

### Action-only source qualification

The tensor projector also exposes `action_only=True`, returning a
`NativeModalAction` for the identical finite Galerkin Hamiltonian. The source
owner can obtain the lowest state with the existing sparse eigensolver while
increasing analytic quadrature independently, without forming a dense H.
Both one-dimensional and column-shaped SciPy matvec inputs are supported.
The action, its lowest eigenvalue and the column contract are checked against
the dense projector; sixteen focused VCI/rate tests pass on Oracle.

`qualify_native_vci.py` compares common and separate-state normal-coordinate
VCI on one explicitly frozen three-dimensional slice of 4-pyrone (common modes
14, 21 and 23). Other common coordinates are fixed at the midpoint of the two
harmonic minima. Each surface uses the complete unchanged native function on
that slice and its full projected constant kinetic matrix. This is neither
the earlier C3 model nor an all-mode molecular FGR result. The standard route
uses the existing exact harmonic Duschinsky overlap owner; the common route
uses the identity between its shared modal functions. The same line/FGR
services process both. No intensity renormalization is performed.

At 44 Gauss-Hermite points per axis, a 7770-state acceptor takes 35.77 s common
versus 35.44 s standard for preparation plus full diagonalization, using eight
solver threads on Oracle. The corresponding overlap step takes 1.05 s common
versus 4.63 s standard. These are component timings and do not establish a
matched-accuracy total speedup. Three increasingly large shells still fail the
rate agreement test despite a spectral L1 difference around 3.4e-4.

A separate source quadrature refinement uses 128 points per axis, the
1771-state source space on both surfaces, and action-only source solves; the
3654-state, 64-point acceptors are reused without recalculation. The source
preparation/solves take 52.95 s common and 65.20 s standard. The diagnostic
slice rates are 223.85 and 263.08 s^-1, respectively: a 14.9% disagreement.
Spectral L1 disagreement is 3.38e-5. TI/TD agreement within each representation
is about 4.1e-5/2.8e-5 relative. These numbers are diagnostic, not accepted
molecular rates. Source-tail, quadrature and acceptor-space convergence remain
open, and neither representation is certified preferable. Raw reports retain
all preceding failed/sensitive controls and their declared finite spaces.
