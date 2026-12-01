# TRINITY curvilinear GVPT2 contract

The versioned rules for selecting resonance edges, constructing complete
polyads and truncating their basis are in
[`TRINITY_VP2TD_POLYAD_PROTOCOL_V1.md`](TRINITY_VP2TD_POLYAD_PROTOCOL_V1.md).
The scientific polyad protocol applies to both curvilinear and Cartesian
representations; a resource cap never silently removes a resonant state.

This contract records the complete scientific stack for perturbative
vibrational, rovibrational and thermochemical treatments in nonredundant
curvilinear SONIC coordinates. It is based on three archived sources:

1. Mendolicchio and Barone, JCTC 2024, DOI `10.1021/acs.jctc.4c00857`:
   vibrational/rovibrational property averages, DeltaBvib and isotopic
   transformations;
2. Mendolicchio and Barone, JCP 2025, DOI `10.1063/5.0252006`: curvilinear
   ZPVE, partition functions and thermodynamic functions;
3. Mendolicchio, *Generalization of Darling-Dennison Resonances via
   Curvilinear Coordinates within the GVPT2 Framework* (manuscript in
   preparation): the full Fermi/Darling-Dennison perturb-then-diagonalize step.

## Two representations are mandatory

TRINITY retains Cartesian and curvilinear results together.

- The Cartesian/3N channel owns Cartesian electronic property derivatives,
  remains the route for VCD/ROA, and provides an independent check of IR and
  Raman intensities.
- The curvilinear channel owns the nonredundant SONIC potential, Wilson GF
  modes, the rovibrational kinetic metric and its derivatives. With complete
  dipole or polarizability derivatives in the same dimensionless modes, it
  also evaluates IR or Raman transition moments through second order in the
  curvilinear Hamiltonian used for VPT2/GVPT2.

The channels share one equilibrium geometry and provenance record. Selecting a
channel for an observable never deletes the other channel.

## Hamiltonian data

The curvilinear perturbative Hamiltonian must include, through second order:

- cubic and quartic potential derivatives;
- first and second derivatives of the non-diagonal vibrational kinetic metric;
- the equilibrium curvilinear pseudopotential;
- the effective eta, b, sigma and rho tensors used by the diagonal and
  off-diagonal contact-transformed Hamiltonian.

In Mendolicchio's convention these are derived from the input force and
metric derivatives, rather than supplied as independent arrays:
`eta_ijkl = f_ijkl + g_ij,kl + g_kl,ij`,
`b_ijkl = f_ijkl + 2*g_ij,kl + 4*g_ik,jl`,
`sigma_ijk = f_ijk - g_ij,k - g_ik,j - g_jk,i`, and
`rho_ijk = f_ijk - g_ij,k + g_ik,j + g_jk,i`.
TRINITY evaluates the equivalent oscillator-operator contractions from
the raw arrays; it does not allocate four extra dense effective tensors.
The `tau` in `J_tau` denotes a rotational axis; the separate `tau'`
coefficients of the rovibrational study are quartic centrifugal-distortion
constants. Neither is an additional input to the vibrational IR transition
moment at `J=0`.

A potential-only transformation is invalid for curvilinear GVPT2. Only a
full-rank `3N-6` SONIC basis (`3N-5` for a linear molecule) is accepted. A
rank-deficient transformation is an error, not a request for a redundant-
coordinate pseudoinverse.

`sonic_vpt2_x_matrix(field)` evaluates the nonresonant algebraic
Mendolicchio expressions for every diagonal and off-diagonal element
of the anharmonicity matrix from `eta`, `rho`, and `sigma`. It uses the
complete modal F3/F4/G′/G″ field and returns a symmetric matrix in
cm⁻¹ without enumerating virtual vibrational states. `solve_sonic_vpt2`
includes that matrix as `x_matrix_cm`. Any nonzero resonant denominator
raises and must be handled by GVPT2. The residual local quadratic
`KQ`/`KCC` corrections are evaluated by `solve_local_algebraic_x`.
It accepts dimensionless local-mode frequencies, `Kq`, `Kp`, and
F3/F4/G′/G″ in cm⁻¹, and returns the reference matrix and separate
algebraic `KQ` and `KCC` matrices, plus their sum. The implementation
normal-orders finite ladder polynomials and extracts the coefficients
of `n_i(n_i-1)` and `n_i*n_j`; it does not sum over virtual states.
It rejects resonant denominators for variational-polyad treatment.
`sonic_vpt2_x_matrix` instead uses a diagonalized harmonic reference
with no residual `K` input.

## Rovibrational properties and isotopologues

The 2024 formulation is the normative source for DeltaBvib. For every
isotopologue TRINITY must rebuild the mass-dependent Wilson GF problem, Eckart
embedding, rotational and rovibrational metric blocks, and their derivatives.
The ground-state correction is obtained from the first vibration-rotation
interaction constants, equivalently from the diagonal second derivatives of
the rotational metric together with the rovibrational couplings. Potential
and kinetic derivatives are transformed from the parent with the same
curvilinear Duschinsky map. Three-distinct-mode cubic constants must be retained
because they enter the isotopic transformation even when they do not appear
explicitly in the final semidiagonal DeltaBvib expression.

The Cartesian 3N transformation remains an independent validation route and
the source of property derivatives used for intensities. Agreement of the two
routes on rigid molecules is a required regression test.

### Implemented isotope-to-MORPHEUS contract

The executable owner is `matrix-trinity`. Its public
`curvilinear_deltabvib_from_definitions` service accepts the mass-independent
nonredundant internal F2/F3 field, equilibrium `B` and `B-prime`, geometry,
element symbols and isotope definitions. For each definition it:

1. assigns exact isotope masses and solves a fresh Wilson GF problem;
2. constructs and validates the orthonormal mass-weighted modes;
3. transforms the complete internal cubic tensor into that isotope basis,
   including the harmonic-times-`B-prime` curvature contribution;
4. rebuilds principal-axis inertia derivatives and Coriolis matrices; and
5. stores mode-resolved metric, Coriolis and potential alpha components before
   contracting DeltaBvib as one half of their mode sum.

The versioned `matrix.trinity.curvilinear-deltabvib.v1` audit artifact carries masses
implicitly through the substitutions, isotope-specific frequencies, all alpha
rows, excluded modes, asymmetric-top representation and provenance. Its reader
rejects a stored DeltaBvib inconsistent with the alpha components. MORPHEUS
uses the corresponding `DELTAVIB_MHZ` values cached in XYZin as authoritative
for semiexperimental refinement. If any requested XYZin row is missing,
MORPHEUS invokes TRINITY to calculate and persist it before continuing; it does
not calculate the curvilinear correction itself. Its separately transformed
Cartesian result is retained only for property derivatives and numerical
validation, never averaged with the TRINITY value.

TRINITY may satisfy the request through analytic-gradient or Hessian stencils
and may use Cartesian normal modes or isotope-specific SONIC GF modes. Each
provider declares both choices and its supported downstream purposes. The
service layer selects among the available providers: semiexperimental
structure prefers SONIC GF, while independent representation validation
prefers Cartesian normal modes. The selected method, derivative source, mode
basis and purpose are written into the XYZin provenance.

## Thermochemical branch

The 2025 formulation is the normative source for curvilinear ZPVE and
thermodynamic functions. TRINITY must provide:

- the VPT2 curvilinear zero-point energy, including the equilibrium
  pseudopotential;
- a vibrational partition function based on the corrected zero-point and
  fundamental energies;
- vibrational internal energy, entropy and heat capacity obtained consistently
  from that partition function;
- the HDCPT2 smooth replacement of singular Fermi contributions for
  thermochemistry;
- exclusion or a separate one-dimensional treatment of a selected soft mode
  when the perturbative expansion is not appropriate.

HDCPT2 regularizes the statewise perturbative denominator across near
resonances. At exact degeneracy the two diabatic limits have opposite signs;
the implementation uses their symmetric principal value and reports how many
coupled pairs met the numerical degeneracy tolerance. This statewise quantity
is not continuous across a true crossing. Adiabatic spectral levels and a
partition function through such a crossing require explicit polyad
diagonalization. Spectroscopic transition energies use GVPT2 below.

### Executable nonresonant SONIC VPT2

`matrix_trinity.acquire_sonic_vpt2_from_cartesian_evaluator` implements the
nonresonant ground state and fundamentals from SONIC Wilson GF modes. A LINK
or other electronic calculator supplies the Cartesian gradient and Hessian at
each point of a smooth body-fixed SONIC geometry realization. SMITH's
`curvilinear_hessian` transforms every Hessian, retaining the
gradient-times-second-backtransform term at displaced, nonstationary points.
TRINITY simultaneously builds the full vibrational/rotational contravariant
metric from geometry t vectors and obtains its first and required second
derivatives by finite differences. Mixed metric derivatives require geometry
points but no additional electronic Hessians. The full metric determinant
supplies the equilibrium Podolsky term `Vg`.

The implementation evaluates equations 11–19 of Mendolicchio's 2026
*Generalization of Darling-Dennison Resonances via Curvilinear Coordinates
within the GVPT2 Framework* manuscript as oscillator matrix elements:
`H1 = f_ijk q_i q_j q_k/6 + g_ij,k p_i q_k p_j/2` and
`H2 = f_ijkl q_i q_j q_k q_l/24 + g_ij,kl p_i q_k q_l p_j/4 + Vg`.
The underlying [2025 thermochemistry formulation](https://doi.org/10.1063/5.0252006)
gives the same kinetic and potential expansion. The default Hessian
acquisition supplies the semidiagonal quartic sector and the metric-second
sector required by the ground state and fundamentals. `complete_quartic=True`
adds four mixed Hessians per mode pair and obtains complete F4 and G2 tensors
for GVPT2. A near-zero perturbative denominator is an error requiring GVPT2,
not a silently discarded term.

`matrix_trinity.solve_sonic_gvpt2` accepts a *complete* SONIC F2/F3/F4 and
G/G′/G″ field. It constructs deperturbed diagonal energies, classifies 1–2,
1–1, 2–2 and 1–3 pairs, retains selected nonzero couplings, diagonalizes each
connected polyad and reports state compositions and assigned transitions.
The 1–2 coupling and both fundamentals for a two-mode Fermi field agree with
TARS 1.10.49 to the displayed precision; an independent quartic 1–1 matrix
element also agrees. `acquire_sonic_gvpt2_from_hessians` and its Cartesian
evaluator adapter use the complete mixed Hessian stencil. Candidate pairs are
generated from compatible excitation patterns instead of scanning every pair
of states. The acquired field can be stored in a versioned,
checksum-verified restart file and read back for repeated resonance analyses.

`sonic_gvpt2_spectrum` projects dipole and polarizability transition moments
through the polyad eigenvectors, reporting IR intensities and Raman strengths
with intensity borrowing. Its existing `transition_order="first"` behavior
accepts partial property derivatives and optionally adds first-order cubic
mechanical corrections. `transition_order="second"` requires the complete
first, second and third derivatives of each requested property, plus the
complete SONIC field. It contracts D1/D2/D3 with F3/F4/G′/G″ through second
order, dresses both ground and excited states, normalizes the polyad basis,
and excludes internal resonances from external denominators. The same formula
covers fundamentals, overtones and combinations represented in the retained
state basis. The polyad eigenvectors then redistribute their strengths.
The second-order result exposes `dipole_moment_orders_au` and
`ir_intensity_orders_km_mol` for the explicit zeroth-, first-, and
second-order algebraic intensity coefficients at fixed transition
frequency. The reported `ir_intensities_km_mol` remains the positive
squared intensity of the complete second-order transition moment;
it therefore also retains products beyond strict second order.
Incomplete property surfaces fail explicitly in this mode. Setting G′=G″=0
recovers the rectilinear normal-mode expressions. The field still uses the
equilibrium approximation for the geometric pseudopotential; nonconstant
terms of that potential and higher-than-cubic property derivatives are not
provided by this contract. VCD/ROA are not included.

The versioned KeyMaker single-mode route
`trinity-esalci-gvpt2-ir-single-mode.v2` is an explicit approximation to
this complete-field contract. It obtains full F3, semidiagonal F4, G1 and
single-mode G2 from the reference and ± displacements of one normal mode at
a time, and keeps only Fermi polyads. Analytic dipole Jacobians at these
points supply full D2 and semidiagonal D3; dipole values alone supply only
diagonal derivatives from ±h and ±2h. Components requiring two displaced
modes are zero by protocol, never silently described as measured.

The general TRINITY Hessian and Cartesian-evaluator acquisition APIs accept
Wilson B and Cartesian B′ callbacks in the frozen SONIC chart. Their Cartesian
derivatives must be with respect to bohr; the internal-coordinate units depend
on the frozen chart. The chart tangent converts B′ to derivatives
with respect to the internal coordinates. The same acquisition path also
accepts an already validated G′ callback.

`trinity-esalci-gvpt2-ir-analytic-metric.v3` retains the single-mode
electronic stencil for F3, semidiagonal F4 and semidiagonal D3, but recovers
the mixed vibrational metric derivatives without pair-mode points. For the
frozen chart, SMITH supplies the coordinate definition and Wilson B. The
complete sparse B′ builder currently resides in `matrix_zaff.bmatrix_derivative`
and uses that same frozen SMITH definition; its reported numerical fallbacks
must be rejected when the analytic-metric protocol is requested. The callbacks
provide Wilson B and its Cartesian derivative;
TRINITY contracts B′ with the chart tangent and evaluates
`G = B M⁻¹ Bᵀ` and
`G_,k = B_,k M⁻¹ Bᵀ + B M⁻¹ B_,kᵀ` analytically. The complete
`G_,kl` is then a centered difference of this analytic `G_,k` at the
reference and ± displacements of a **single** mode `l`. The full
rovibrational metric values at those same points still determine the
geometric pseudopotential. No pair-mode Hessian, dipole or metric point is
requested. The v3 callback contract requires analytic B′; its current input
gate checks callback presence, so callers using the sparse builder must also
inspect and reject `numerical_fallback_primitives`. The old v1
complete and v2 single-mode routes remain unchanged.

`trinity-esalci-gvpt2-ir-smith-metric.v4` constructs those callbacks directly
from a frozen SMITH definition. At the reference geometry it finds and verifies
one fixed row transform `C` such that `B_ESALC-I = C B_SMITH`. At every stencil
point it uses `B_ESALC-I = C B_SMITH` and
`B′_ESALC-I,bohr = (bohr-to-angstrom) C B′_SMITH,angstrom`. This handles mixed
length/angle SALCs without assuming a single unit factor per row. The sparse
builder's `numerical_fallback_primitives` must be empty at every point; any
fallback aborts before the spectral result is returned.

`solve_sonic_hdcpt2` includes F3, F4, G1, G2 and equilibrium `Vg`, applies
the HDCPT2 cubic denominator, and returns corrected ZPVE, fundamentals and
an effective x matrix. The default thermochemical branch explicitly sums
effective-x multiquantum levels through a stated excitation cutoff; it
reports the highest-shell Boltzmann fraction to expose truncation error.
The `oscillator` option retains the analytic corrected-fundamental product,
and a purely harmonic x matrix uses the exact harmonic product. The x-level
model is local to the equilibrium well and must stop before unphysical
nonpositive excitation energies. The `matched_spt` option sums complete
effective-x shells through the chosen cutoff and continues each boundary
state with a disjoint harmonic tail. Its frequency along the occupied boundary
mode is the last explicit transition; subsequent modes use the local x-matrix
transition. The tails are anchored at the explicit boundary energies, so no
state is omitted or counted twice. A zero-shell cutoff is the Truhlar-Isaacson
SPT expression: anharmonic ZPVE and harmonic-product denominators using the
fundamental transitions. The reported tail fraction is the actual contribution
of the analytic continuation at each temperature.

`sample_hdcpt2_quantum_wang_landau` samples integer occupation vectors with
total quanta at most N, using symmetric addition, removal and transfer moves.
It evaluates the explicit HDCPT2 x-matrix energy without electronic calls.
SENTINEL owns the discrete Wang-Landau sampler and its density-of-states
diagnostics; TRINITY passes the HDCPT2 x matrix and converts its sampled
partition moments into thermochemical quantities.
With `walkers>1`, independent bias/histogram walkers run in batches through
PyTorch on CPU, CUDA, or Apple MPS (`device="auto"` selects an available GPU).
The default `precision="auto"` uses FP32 on GPU and FP64 on CPU;
`precision="float32"` can also be requested explicitly. MPS requires FP32.
Random proposals are generated on the selected device, and walkers do
not share mutable bias entries. Each walker's DOS is separately normalized
before averaging, so no concurrent histogram updates race with other walkers.
The batched path requires the optional `matrix-trinity[gpu]` dependency,
which selects SENTINEL's GPU extra.
The requested N is cut back automatically to the last complete shell for which
all single-quantum increments are provably positive. This conservative test
prevents the local quadratic expansion from reaching negative high-occupation
energies. The result reports requested and actual N. The density of states is
normalized to the exact count C(m+N,N); the sampled density, visited energy
bins, ground-bin estimate, refinement count and remaining modification factor
are reported as convergence diagnostics. Thermal moments use energies sampled
within each bin. The Wang-Landau estimate remains stochastic and needs
convergence checks; normalizing it does not make an undersampled DOS exact.
The existing SENTINEL Wang-Landau engine samples continuous geometries;
the quantum adapter is separate from that geometry explorer.

A selected soft mode can be excluded from
perturbative corrections. At a true resonance crossing,
`solve_sonic_gvpt2_thermochemistry` sums the adiabatic GVPT2 levels over the
complete stored excitation shells, including mixed polyads, and reports the
highest-shell Boltzmann fraction. The finite-shell cutoff must be checked at
each temperature before interpreting the thermal functions.

An archived water field generated with the resident MATRIX-GFN2 analytic
Hessian and its SONIC geometry/metric stencils provides a reproducible TARS
comparison. The field has nonzero G1, G2 and `Vg`. TRINITY reproduces the
TARS VPT2 fundamentals and four GVPT2 polyads to numerical precision.
GFN2 analytic dipole and polarizability gradients at 19 displaced geometries
give independent intensity data. The three fundamental IR intensities agree
within 4% and Raman strengths within 2% with TARS transition moments;
one strongly mixed two-quantum IR band agrees within 12%. Weak bands show
larger differences because TARS includes higher-order transition terms and
its property routine omits curvilinear kinetic corrections.

For rotation, the existing TRINITY internal-coordinate isotopologue service
already calculates mode-resolved DeltaBvib. The
`curvilinear_qcent_from_sonic_state` entry point now calculates Watson quartic
centrifugal distortion from the *same isotope-specific SONIC GF modes*. It
centres and rotates the geometry into principal axes, constructs correctly
mass-scaled inertia derivatives and calls MATRIX QCENT through an explicit
derivative interface. A laboratory-frame rotation/translation regression
checks the resulting A- and S-reduction constants. This is the harmonic
Wilson centrifugal distortion contribution for nonlinear rotors; the full
curvilinear rovibrational operator and experimental benchmarks still require
separate validation before claiming higher-order rovibrational accuracy.

## Resonance classes

The resonance engine must evaluate:

1. type-I and type-II 1-2 Fermi interactions;
2. 1-1 Darling-Dennison interactions;
3. 2-2 interactions between two combinations, an overtone and a combination,
   and two overtones;
4. 1-3 interactions between a fundamental and a ternary combination, a
   fundamental and an overtone-plus-fundamental state, and a fundamental and a
   second overtone.

The diagonal states use deperturbed VPT2 energies. Active off-diagonal
interactions define a graph; its connected components are resonance polyads,
which are diagonalized independently.

## Default selection policy

All thresholds are explicit, configurable and serialized:

| Quantity | Default |
|---|---:|
| Fermi energy window | 200 cm-1 |
| Darling-Dennison energy window | 100 cm-1 |
| Martin-test threshold | 1 cm-1 |
| Darling-Dennison matrix-element threshold | 3 cm-1 |

Fermi candidates are screened by energy proximity and the Martin test before
the deperturbed diagonal energies are assembled. Darling-Dennison candidates
are screened by energy proximity and interaction magnitude. The final report
must list rejected and accepted candidates, the reason for each decision,
polyad membership, eigenvectors and intensity borrowing whenever Cartesian
transition-property information is available.

## Validation ladder

- Oxirane: convergence of eigenvalues with the off-diagonal cutoff.
- Formaldehyde: strong Fermi resonance and recovery of the observed pattern.
- Formamide: interoperability with a reduced-dimensional variational treatment
  of the amino out-of-plane large-amplitude motion.
- Nitric acid: all resonance classes through three-quanta excitations.
- Benzoic acid and aspirin: medium-size and dual-level transfer tests.

The Cartesian and curvilinear routes must agree for rigid, well-conditioned
systems within declared numerical tolerances. Reduced coupling in SONIC is a
performance and interpretability advantage, not permission to omit physically
active three-mode or resonance terms.

## Versioned coordinate-chart consistency assessment

`matrix-trinity.chart-consistency.v1` is evaluated after transporting the
complete second-order field and D1/D2/D3 to a common harmonic gauge, then
repeating VP2TD with the same resonance policy. The assessment records every
native and transported I/C fundamental difference and the transported IR
difference. For semi-rigid modes the benchmark uses 0.5 cm-1 in frequency
and the larger of 0.5 km/mol or 2% of the band's intensity in IR. The
absolute and relative limits are serialized in the result; neither may be
changed silently between comparisons. Polyad roots are reported separately.

Modes identified as large-amplitude motions are assigned to the DVR branch
before the comparison. Their record contains the native and reference
potential intermode cubic-coupling norms and the DVR diagnostic; a missing DVR
record makes the assessment incomplete. The DVR record uses
`matrix-trinity.large-amplitude-dvr.v1` and must pass its declared grid-gap,
grid-IR, and path-overlap checks. The localization ratio of cubic intermode
norms is reported as an observation, not used as a pass criterion. The saved
glycine-I torsion gives a first DVR gap of 68.991 cm-1, grid differences of
0.041 cm-1 and 0.034 km/mol, path overlap 0.9992, and an ESALC-I/C
intermode-norm ratio of 0.0353. No I/C VPT2 equality threshold is
applied to this torsion. Passing this check establishes consistency of two
finite-order coordinate representations on the same electronic field, not
accuracy against an external spectral reference.

## Frozen KeyMaker evidence gate

`trinity-chart-evidence-validation.v1` is the approved read-only KeyMaker
action for archived chart evidence. An electronic stencil archive must be
paired with its external manifest. The gate checks the archive SHA-256,
embedded manifest, exact member list, member sizes and SHA-256 of every
member. Each declared large-amplitude mode, numbered from one at the CLI,
requires a matching passing `matrix-trinity.large-amplitude-dvr.v1` report.
The report's numerical acceptance criteria are recomputed, and all source
files listed in it must match their recorded SHA-256 values. An empty check,
an unmatched mode, or incomplete evidence fails closed. Electronic and DVR
evidence from different molecules are validated in separate calls. Any
change to these gates requires a new protocol version and frozen library
fingerprint; existing manifests remain immutable.
