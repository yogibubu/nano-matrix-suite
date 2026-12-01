# SATI Golden Rule rates with Wang–Landau energy sampling

`matrix_trinity.wang_landau_nonradiative_rate` connects SENTINEL's frozen,
windowed Wang–Landau sampler to a cross-surface nonradiative Fermi Golden Rule
sum. It samples final-surface occupation states, obtains their density of
states from WHAM, and accumulates the transition strength in each energy bin.
The rate is the bin sum

\[
k = \frac{2\pi}{\hbar}\sum_b g_b\,
\langle |V_{if}|^2\rangle_b\,
L_\Gamma(E_{\rm origin}-E_b),
\]

where `g_b` is the sampled density of states, the conditional average is
measured only with the frozen Wang–Landau bias, and `L` is the requested Voigt
profile. The electronic coupling is supplied in Hartree. For emission, the
harmonic model is oriented from the electronic initial state to sampled final
states; the model retains its Duschinsky map and displacement.

## Energy and transition models

The energy sampler accepts the same fundamentals, symmetric effective `X`
matrix, and optional falling-cubic `Y` tensor as
`sample_integer_windowed_wang_landau`. For low-level assigned GVPT2 or
variational energies, `diagonal_anharmonicity_from_assigned_levels` fits `X`
from the ground, fundamental, overtone, and combination levels. One-quantum
terms can then use composite fundamentals while `X` retains the fitted
two-quantum corrections.

By default, transition strengths are harmonic FC overlaps (including
Duschinsky rotation and displacement) with the supplied constant coupling.
For selected-state variational methods, `transition_strength_callback` can
provide one squared coupling in Hartree squared per sampled occupation. That
allows the sampling/integration layer to use wavefunctions produced by a
separate solver without changing the rate machinery. The default harmonic
callback samples an anharmonic diagonal energy model and its DOS, but does not
provide coupled anharmonic high-state wavefunctions. It must not be reported
as a fully variational anharmonic rate. Initial-state thermal populations are
not yet included; the implemented path is emission from the vibrational ground
state.

For large mode counts, `harmonic_block_tolerance` can remove weak
off-diagonal elements from the final-state Gaussian recurrence matrix. The
remaining connected mode blocks are evaluated independently, avoiding a
single recurrence cache spanning all modes. Zero (the default) retains all
matrix elements. A positive threshold is an approximation: the result reports
the block sizes and Frobenius and maximum-element norms of the removed matrix.
Report rates only after checking convergence against tighter thresholds; the
removed matrix norm alone is not a rate-error bound.

`sam_vpt2_transition_strength_callback` adapts the existing explicit-state
SATI SAM VPT2 contraction to the callback interface. It preserves the SAM
validity checks: if a sampled state is resonant or outside the declared
perturbative norm, it raises the SATI diagnostic and the run cannot silently
fall back to harmonic strengths. For sampled states requiring resonant
variational treatment, provide a callback backed by an appropriate selected
polyad or contracted solver. The current finite-basis HDC TI workflow assigns
energy-ordered eigenlevel IDs and does not yet provide a general mapping from
arbitrary high occupation rows to those eigenstates.

```python
from matrix_trinity import wang_landau_nonradiative_rate

result = wang_landau_nonradiative_rate(
    harmonic_two_surface_model,
    final_fundamentals_cm,
    final_x_matrix_cm,
    [soc_hartree, 0.0, 0.0],
    channel_weights=[1.0, 0.0, 0.0],
    gaussian_sigma_cm=21.23,
    inverse_temperatures=(1.0,),
    sampler_controls={
        "energy_bins": 4096,
        "ladders": 8,
        "adaptation_steps": 2_000_000,
        "measurement_steps": 1_000_000,
    },
    # Optional: electronic gap plus initial-minus-final vibrational ZPE.
    vibronic_origin_cm=origin_cm,
    # Optional variational/contracted state-resolved strengths:
    # transition_strength_callback=my_strengths,
)
```

The sampler diagnostics and per-bin state counts are returned with the rate.
Interpret a result only when the measurement is complete, the stochastic and
energy-tail criteria pass, the result is stable to bin refinement, and the
energy model remains valid throughout the sampled domain. Existing radiative
cascade rates describe intrastate Einstein-A relaxation and do not replace the
cross-surface transition-strength observable required here.

The FGR estimator samples the transition observable at `observable_stride`
Markov steps during frozen measurement. For targeted FGR runs,
`frozen_energy_weights` changes the frozen energy histogram while WHAM
corrects the bias; `sampling_profile_floor` builds a profile-shaped target and
prevents window overlap from disappearing. The estimator evaluates
`|V_if|^2` times the Voigt profile at each sampled anharmonic energy, then
integrates that weighted observable against the DOS. It returns ladder-resolved
estimates and an uncertainty interval. `diagnostics.converged` includes the
rate error, missing ladder-bin, and omitted-profile-tail checks; it is stricter
than the Wang--Landau partition convergence flag. If ladder bins had to use a
pooled mean, the interval is labeled descriptive and the rate is not qualified.

The occupation sampler also accepts an optional
`multi_quantum_move_probability`. With nonzero probability it proposes either
a two-quantum change in one mode or simultaneous one-quantum changes in two
modes; all inverse proposals have equal probability, preserving detailed
balance. Diagnostics report attempts and acceptance separately for these moves
and for the existing single-quantum and mode-transfer moves. This option is
intended to improve mixing among different occupations at similar energies;
its acceptance and independent-ladder rate uncertainty must be checked for
each calculation.

Integer REWL checkpoints can be saved and loaded with
`save_quantum_rewl_checkpoint` and `load_quantum_rewl_checkpoint`. The portable
NPZ format stores numerical arrays without pickle and validates the sampler's
existing model/grid signature on resume. In the 4-pyrone runner,
`--checkpoint-file PATH` saves the latest returned checkpoint and
`--resume-checkpoint PATH` continues it. Increase `--measurement-steps` when
resuming a frozen phase; the value is the desired cumulative total, so only the
additional steps are sampled. This lets a run continue when its previous
frozen sample failed to visit a required energy bin.

The complementary `importance_nonradiative_rate` API samples the FGR sum
directly. SENTINEL's `sample_integer_occupation_importance` draws independent
occupation vectors from a normalized mixture of product Poisson and product
geometric probabilities. TRINITY derives the initial proposal means from the
harmonic vacuum transformed to final normal coordinates, including Duschinsky
mixing, frequency changes and displacement, and tilts their mean energy toward
the vibronic origin. Two independent pilot rounds then fit the occupations of
states that actually carry the profile-weighted strength. Production uses a
fixed proposal and excludes every pilot sample from the reported rate.
Production also retains a 10% defensive mixture of the initial energy-tilted
proposal; its probability is included in every importance weight. This keeps
support from becoming too concentrated when pilot effective sample sizes are
small.

For each production state the estimator accumulates
`|V_if|^2 * profile(E_origin - E(n)) / q(n)`. Here `q(n)` is the full mixture
probability, irrespective of the component that generated the draw. Rejected
states outside the certified occupation and requested energy bounds contribute
zero and remain in the sample denominator. This estimates the sum on that
finite domain without a DOS estimate or a Markov chain normalization.

```python
from matrix_trinity import importance_nonradiative_rate

rate = importance_nonradiative_rate(
    model, fundamentals_cm, x_matrix_cm, coupling_hartree,
    sampler_controls={"max_total_quanta": 64, "energy_max_cm": energy_limit_cm},
    importance_controls={"replicas": 8, "samples_per_replica": 100_000},
)
```

The report includes independent replica errors, a pooled iid error, effective
sample size and the largest sample's fraction of the total contribution.
`finite_domain_precision_passed` requires relative error at most the requested
rate tolerance, at least 100 effective samples, and no single contribution
above 1%. This is a precision diagnostic, not a completeness certificate.
`transition_rate_converged` remains false until extension of the finite domain
and the transition-wavefunction approximations are separately qualified.
Changing `proposal_scale` or `pilot_rounds` allows a proposal-sensitivity check;
changing the seed gives independent production and pilot samples.

For genuinely anharmonic transition wavefunctions,
`matrix_trinity.vibronic_variational` provides a separate finite variational
path. `solve_quartic_variational` diagonalizes the supplied bare `H0+V3+V4`
in complete harmonic excitation shells. It does not complete or regularize the
Hamiltonian with HDC. Potential-only fields must pass a confinement check, and
state/memory budgets are checked before allocation. Energy residuals and the
probability on the outer four shells are returned for every selected eigenstate.

`project_anharmonic_potential` transports the entire declared low-level F3/F4
polynomial under `q_source=A q_target`, including phases and frequency scaling,
and inserts the explicitly supplied high-level harmonic frequencies as H0.
This avoids adding an anharmonic field to already corrected fundamentals.
For incomplete Gaussian data the source must be declared
`semidiagonal_model`; no second truncation is applied in the target basis.

`embed_variational_states` places an active block into the complete modal
space with harmonic-vacuum spectators and adds their ZPE. Then
`variational_vibronic_transitions` evaluates `U_f^dagger S(J,K) U_i` using an
exact finite Gaussian recurrence. The full Duschinsky map, displacement and
vacuum spectator integrals are retained, with no coefficient or matrix-edge
threshold. Eigenlevel indices are explicitly energy ordered; they are not
harmonic occupations. Emission reverses both surfaces and the mode map.

These APIs return selected transition amplitudes, squared couplings, actual
variational energy differences and selected partial FGR sums. They do not
certify a total rate: excited spectator states, larger active spaces, basis
convergence and the accuracy of the local quartic PES require separate checks.
In particular, variational strengths cannot simply replace the callback in a
diagonal-occupation sampler while retaining its old energy formula. Both the
state labels and their variational energies must be propagated in a subsequent
spectator-state summation.

The general `variational_spectator_nonradiative_rate` API performs that next
summation. For each harmonic spectator occupation it evaluates the complete
active transition vector `U_f^dagger S(J,K;n_s) U_i[:,0]`, and sums all supplied
active eigenlevels explicitly with their actual variational energies. Only the
spectator occupations are importance sampled. Their energies are harmonic;
the active eigenlevel indices are never substituted into an occupation-energy
polynomial. The current initial state is the variational ground state with
initial harmonic-vacuum spectators.

The declared finite spectator domain is `sum(n_s)<=max_spectator_quanta` and
`E_s<energy_max_cm`. It is not a bound on total active plus spectator quanta.
Production has independent replicas and a normalized Poisson/geometric proposal
with exponential energy tilting of its modal means. A separate pilot may adapt
those means; the fitted weight is reduced when the pilot effective sample size
is small. A 10% defensive mixture of the untilted harmonic number marginals
retains coverage of low-energy reference configurations. Every contribution
uses the full mixture probability, and pilots are excluded from production.

The same draws also integrate a matched harmonic reference: the same electronic
gap, harmonic active HO basis and spectator domain, with harmonic wavefunctions,
harmonic energies, and harmonic ZPE. Each rate has independent-replica and pooled
iid errors. The ratio error uses a paired delta method across replicas and
remains descriptive until the precision and largest-weight checks pass.

`VariationalSpectatorObservable` exposes the two conditional observables for
other sampling or deterministic enumeration tools. Its overlap kernel reuses
the full Gaussian generator and sums the coupled active eigenvectors without
coefficient pruning. `matrix_zero_tolerance=0` is exact. An explicitly nonzero
threshold factors the Gaussian recurrence after removing weak off-diagonal
generator entries; removed norms and grid sizes are reported. This approximation
does not factor the variational wavefunctions or replace the Duschinsky map by
parallel modes. It requires separate controls against the exact kernel and
threshold sensitivity checks. A grid-budget failure terminates the calculation;
the corresponding sampled state is never discarded or given a harmonic fallback.

```python
from matrix_trinity import variational_spectator_nonradiative_rate

result = variational_spectator_nonradiative_rate(
    model, initial_variational_states, final_variational_states, coupling_hartree,
    max_spectator_quanta=33, samples_per_replica=8192, replicas=8,
    matrix_zero_tolerance=0.0,
)
```

The report always retains finite-model scope. Basis/active-space convergence,
spectator-domain extension, the omitted active/spectator anharmonic couplings,
the Gaussian-kernel approximation (if requested), and stochastic convergence
are distinct requirements for a qualified molecular rate.


### Independent active spaces and energy-bounded variational bases

The two surfaces may have different active mode lists and dimensions. Dominant
one-to-one Duschinsky partners are an initial selection, not a closed active
space: the omitted squared projections must be examined before claiming
convergence. `embed_variational_states` and the spectator observable retain
these independent lists; the final active list alone determines which final
spectators are sampled.

`solve_quartic_variational(..., maximum_harmonic_energy_cm=E)` optionally retains
only HO configurations satisfying both the quanta bound and `nu @ n <= E`,
excluding ZPE from this bound. The polynomial Hamiltonian is still projected
exactly onto the declared basis; no potential terms are removed. Basis states
are generated inside the bounds, not by allocating a larger complete shell.
State and conservative dense-memory budgets are checked before the Hamiltonian
is allocated. Outer-shell and outer-energy-layer probabilities are returned
separately, and both basis limits require convergence checks. This option makes
higher-dimensional active blocks accessible without reducing the energy range
of the requested final eigenstates.

`audit_quartic_confinement` distinguishes a sufficient positive leading-form
certificate, an explicit negative quartic direction, and an uncertified result.
For up to six modes a polynomial-equivalent Gram representation is sought by
redistributing mixed-square coefficients in the Gram null space. Its minimum
eigenvalue is checked after optimization; a successful optimization flag alone
is insufficient. This changes the representation of the same quartic, not the
potential. A negative contraction on a real direction proves that the declared
local quartic is globally unbounded even if all diagonal quartics are positive.
Failure to find a positive certificate is not itself such a proof. No HDC map,
sextic stabilization or other regularization is introduced. A local ground-state
or resonance treatment for such a polynomial would need a separate declared
method and qualification, rather than taking its globally lowest variational
state.

For matched comparisons that only change the initial active space, use an
explicit common `energy_max_cm`, `proposal_energy_tilt_inverse_cm`, seed, replica
size and zero pilot rounds. The automatic energy tilt depends on the variational
origin; even a small origin shift can otherwise change the discrete draws.
The explicit tilt is exclusive of `proposal_scale` and is corrected by the same
full importance probability. When the final spectator list changes, the same
seed does not define a paired occupation sample. Paired errors must not then be
inferred from those replica arrays.

To avoid dense contractions against irrelevant eigenvectors, the spectator
observable contracts only final levels whose computed Voigt profile is nonzero.
For a Gaussian this uses floating-point underflow zeros, without a new numerical
threshold. Nonzero Lorentzian tails remain included. All nonzero-profile
amplitudes still contain the complete selected coupled eigenvectors.


### Local initial states for globally unbounded quartic expansions

`solve_local_quartic_ground_state` solves the supplied bare potential in an
explicit box `[-L,L]^d` with Dirichlet boundary conditions. The kinetic operator
is diagonal in the sine spectral basis; the potential is evaluated on interior
collocation points. Matrix-vector products use discrete sine transforms, without
building a dense multidimensional Hamiltonian. The cubic and quartic coefficients
are unchanged. This defines a distinct local problem, not a stabilization of the
global polynomial or a computed resonance lifetime.

The numerical ground state is projected onto complete harmonic-oscillator
excitation shells, permitting the same full-Duschinsky transition contractions
as other `FiniteVibrationalStates`. The HO norm is measured before normalization;
a loss or aliasing error above the explicit tolerance causes failure. No
individual coefficients are pruned. Grid residuals, coordinate moments, outer
box probability and outer HO-shell probability are returned. Grid, box width
and HO cutoff must be varied independently. One calculation cannot certify a
localized physical state or exclude a deeper artificial well elsewhere.

The default global variational solver continues to reject an uncertified
unbounded quartic. Local states require the explicit local solver and retain
`global_bound_state_claimed=False` and `local_state_convergence_certified=False`.
A qualified finite-domain local initial state may be used in spectator FGR
calculations, while molecular-rate completeness and physical accuracy remain
separate. Finite-box sensitivity does not establish a lifetime.

The 4-pyrone driver accepts a saved local state only with its successful numerical
qualification report. Field, active-mode list, accepted file name and actual file
hash must match. Every resulting rate records both file hashes and the local
initial-state diagnostics; a small-box preliminary state cannot inherit the
qualification of a larger box simply because it was included in the same audit.


The spectator overlap kernel can optionally reuse independent Gaussian-component
factors with `cache_gaussian_components=True` (default false). Basis rows are compressed only by identical occupations on a component,
with inverse indices restoring every original initial/final HO pair. The vacuum
prefactor is applied once to the product. The cache stores at most 64 MiB of
factor arrays and 4,096 entries; eviction changes cost, never contributions.
The selected Gaussian matrix threshold is unchanged, no coefficients are pruned,
and each missing factor is evaluated by the same finite recurrence. A connected
single-component generator keeps the direct path. Cache hits, factor bytes and
grid evaluations are reported independently of the whole-spectator scalar cache.


### External pilot proposals and persistent scalar observables

`variational_spectator_nonradiative_rate` accepts explicit `proposal_means`,
`defensive_proposal_means`, and `defensive_fraction`. Explicit main means are
exclusive of a proposal scale or energy tilt. This reuses SENTINEL's existing
normalized mixture of Poisson/geometric products: every draw is divided by the
full mixture probability, including the broad component. Modal means are floored
by the sampler's declared positive floor. The default remains a 10% untilted
harmonic defensive component. An externally fitted proposal must use pilot data
independent of the production draws; reusing a pilot to define a distribution
does not add its values to production or increase the production sample count.
The benchmark driver records the pilot file hash and rejects an identical seed
or inconsistent spectator axes.

`persistent_cache_path` optionally stores each deterministic pair of anharmonic
and harmonic conditional observables in SQLite. The key hashes the complete
Gaussian matrix, linear vector and vacuum prefactor, both finite HO bases,
variational eigenvectors and energies, frequencies, active/spectator axes,
electronic gap, coupling strength and linewidths. Occupations have an explicit
little-endian integer encoding. A changed model receives a different key;
different proposals and seeds may reuse the same deterministic values. This
cache never supplies random samples, importance weights or normalization factors.

Each pair is committed separately, using WAL and a finite busy timeout for
concurrent replicas/processes. A failed run retains evaluated points, but no rate
is inferred from an incomplete sample stream. Repeating the declared seed and
sample count restarts that stream and reuses committed points; this is observable
reuse, not an RNG checkpoint or continuation with new samples. Connections can
be closed explicitly with `VariationalSpectatorObservable.close()`; the rate
wrapper closes its store after a completed run. Persistent hits, actual inserts
and the model key are returned in diagnostics. The caller creates the cache's
parent directory. The existing bounded in-memory scalar cache remains active.


### Frozen known support and an independently sampled remainder

SENTINEL's `sample_integer_occupation_residual_importance` integrates a frozen
finite catalogue deterministically and estimates only its complement. For known
support C, supplied values f, and the full normalized proposal q,

    K = sum_{n in C} f(n)
    I_hat = K + (1/N) sum_j f(n_j) 1[n_j not in C] / q(n_j).

Known configurations and out-of-domain proposals still consume a production
draw with residual zero; they are never redrawn until an unknown state appears.
This avoids introducing an uncomputed conditional normalization. The known sum
contains each unique occupation once, without an importance weight. The catalogue
and proposal must be frozen independently of the new production streams. The
cache can grow during production without changing that frozen catalogue.

Supplied known occupations must be unique, nonnegative and entirely inside the
declared quanta/energy domain. All named known values must be finite, real and
nonnegative. The caller is responsible for their correctness. The TRINITY rate
wrapper accepts `known_support_states`, `known_support_values`, and an optional
`known_support_model_key`; stored catalogues in the benchmark require a matching
observable fingerprint, file hash and disjoint training/production seeds.

Errors are measured on residual draws; adding K does not change their variance.
The report includes the separate residual ESS and the deterministic fraction.
It also retains `residual_weighted_occupation_means`, before adding back the
known-support occupation moments. These means can train a new proposal for
the remaining contribution using an independent pilot; the full observable's
occupation means need not describe the residual tail. Freezing a new catalogue
or fitting these means requires new disjoint production streams. A nested
extension keeps the same catalogue and proposal and replaces the shorter
estimate rather than being pooled with it.
The ordinary ESS and largest adjusted weight refer to per-draw contributions
`K + residual_weight`, not extra independent observations of K. Rate precision
checks additionally require at least 100 effective residual samples. A residual
estimate of zero with no effective samples cannot qualify a non-exhaustive
catalogue merely because the deterministic part has zero error. This statistical
control still does not certify the physical model or unvisited-tail completeness.

### Analytic spectator-domain bounds for a finite initial wavefunction

`matrix_trinity.vibronic_variational.gaussian_number_moment` contracts a real
Gaussian overlap generator over **all final HO occupations** using the Mehler
identity. It accepts the actual generator matrix, linear vector and log-vacuum
amplitude, a `FiniteVibrationalStates` initial wavefunction, and a log weight
for each final number operator. A finite initial HO polynomial is retained
without coefficient pruning. The resulting initial-state Gram contraction uses
the existing normalized Hermite recurrence and an explicit grid budget.

For initial variables first and final variables last, write the generator as
`g exp(x C x/2 + y A y/2 + y B x + l_i x + l_f y)`. Replace final variables by
`S y`, with `S_kk=exp(t_k/2)`. If every eigenvalue of `S A S` has modulus below
one, Mehler contraction yields
`M(t)=sum_f |<f|G|psi_i>|^2 exp(sum_k t_k n_fk)`.
The routine rejects a non-normalizable contraction. The zero-weight moment is
the actual transformed norm; unitary transformation is **not** assumed. Thus
an explicitly thresholded Gaussian generator can be audited as supplied.

For spectator weights `t_k=t>0` and zero active weights, positivity gives
`sum_(N_s>Q) |<f|G|psi_i>|^2 <= exp(-t*(Q+1))*M(t)`.
Multiplying by the constant-coupling strength, `GOLDEN_RULE_FACTOR`, and the
peak Gaussian profile bounds the omitted rate from the occupation cutoff.
For an energy cutoff `E_cut > origin`, all active excitations are nonnegative,
so the energy-tail rate is bounded by the zero-weight norm times the Gaussian
profile at `E_cut-origin` and the same coupling factor. Adding the two bounds
is a conservative union bound, including overlap between omitted regions.
These are floating-point evaluations of analytic bounds, without an interval
arithmetic rounding enclosure. They concern the declared initial wavefunction,
constant coupling and Gaussian overlap model; they do not qualify active spaces
or the underlying quartic field.

For targeted numerical occupation-tail audits, SENTINEL's importance sampler
also accepts `min_total_quanta` (default zero), forwarded by TRINITY as
`min_spectator_quanta`. Draws below this edge remain zero contributions in
the unconditional proposal denominator. They are never conditionally redrawn.
Frozen-support residual calculations reject known states outside either edge.

### Larger active-space controls

`truncate_local_ground_state_projection` reduces a saved, qualified local
ground-state HO expansion to a smaller complete shell. It retains every
coefficient inside that shell, verifies its norm loss against the declared
bound, reports the original and new cutoffs, and preserves the finite-box
energy. The reduced state is normalized explicitly. A common-draw rate
comparison against a larger projection remains a separate numerical control.

For exactly real potential-only Hamiltonians, the general bare variational
solver accepts opt-in `real_arithmetic=True`. It rejects any nonzero imaginary
Hamiltonian element rather than dropping it, and calls the real Hermitian
eigensolver on the unchanged matrix. Existing conservative memory guards remain
in force. State storage remains complex-compatible; orthonormality validation
uses real arithmetic when all eigenvector imaginary parts are exactly zero.
The default eigensolver arithmetic remains unchanged. The benchmark exposes
this control as `--real-arithmetic`, and can save/reuse final-state files with
field hashes, basis/level controls and file checksums.

An initial-space extension can retain the exact same spectator axes and frozen
proposal, allowing paired replica differences. A final-space extension removes
a spectator axis. The benchmark can marginalize the old product-mixture modal
means onto the remaining axes to form a valid frozen proposal, recording this
subset mapping; the resulting run is **not** a common-draw comparison to the
old final active space. Basis-size controls within that new space can still
use common draws, fixed proposals and identical harmonic references.

`MarginalSpectatorObservable` gives a second route for a final-space
comparison. It exactly sums the newly promoted modes *harmonically in the
reference*, keeping the smaller reference anharmonic block unchanged:
`F_reference_marginal(n_common)=sum_(n_promoted) F_reference(n_common,n_promoted)`.
The inner sum enforces the reference total-quanta and energy domain, has an
explicit state budget, and introduces no conditional proposal normalization.
The remaining modes can then use the larger active model's outer proposal,
axes, seeds and replicas. Both observables are sampled on identical common
draws. Reusable scalar and Gaussian-component caches change evaluation cost,
not the inner sum or physical coefficients.

The reference domain constrains common plus promoted harmonic occupations;
the larger active model's spectator domain constrains only the common modes.
This distinction is retained explicitly and requires its own domain-error
bound. It must not be hidden by silently identifying the two occupation
cutoffs. Differences between the independent full-rate estimates are not
substituted for this paired comparison.

### Sampling signed differences between finite bases

`matrix_sentinel.sample_integer_occupation_paired_difference` estimates two
nonnegative observables on identical integer-occupation draws. It records
their full means and the positive, negative and absolute parts of the change.
The signed mean and replica errors use the actual paired change. Since its
positive and negative per-draw parts have zero product, their summed second
moments give the signed iid variance exactly. Separate full-rate variances
must not be added as if the observables were independent.

Absolute-change weighted occupation means can fit a frozen proposal for a
new independent production stream. The full mixture probability still
corrects every draw. The pilot is excluded from the production average;
the absolute-change ESS and maximum weight diagnose residual rare-event
concentration even when positive and negative changes cancel in the mean.

The portable finite-state worker `scripts/solve_quartic_variational.py` exposes
the same general TRINITY solver for large numerical jobs. Its NPZ input retains
all `SAMVPT2Field` members; the saved state carries the modal-field fingerprint,
input-file checksum, solver diagnostics and elapsed time. A completion event
includes the output checksum. It refuses an existing output. Remote resource
limits and acquisition provenance belong to the submitting campaign manifest.

## Sparse Gaussian spectral density (2026-10-22)

`matrix_trinity.vibronic_sparse` supplies a general route which retains the
complete declared finite HO Hamiltonian but acquires no final eigensystem.
`build_sparse_quartic_hamiltonian` builds CSR directly from the same canonical
F3/F4 operators as the dense solver, without force-constant or coupling
thresholds. The existing bare-potential confinement requirement remains in
force. State, nonzero and construction-memory budgets are explicit.

For a spectator configuration `s`, the overlap kernel prepares a wavepacket
`v_s` in the final active HO basis. With final spectator vacuum ZPE `Z_s`,
`E_target = E_initial - gap - E_spectator - Z_s`, and

```
F_s = |coupling|^2 * <v_s | Gaussian_sigma(H_active-E_target) | v_s>.
```

The default method approximates the **square root** of the Gaussian by a
Chebyshev interpolant `p`, then evaluates `||p(H_active) v_s||^2`. It therefore
returns nonnegative densities without removing final levels outside a window.
A Gershgorin enclosure `[c-R,c+R]` covers the whole finite Hamiltonian.
The sparse filter tightens it by positive diagonal similarities. For every
strictly positive weight vector `w`, with `A = abs(offdiag(H))`,

```
min_i(H_ii - (A*w)_i/w_i) <= lambda(H) <= max_i(H_ii + (A*w)_i/w_i).
```

Power iterations on `A + diag(H)` and `A - diag(H)`, shifted to nonnegative
matrices, propose separate upper/lower weights. Every iterate supplies a
Gershgorin bound; convergence of the iteration is not an assumption. The best
bounds include the unscaled bounds. Positive floors prevent zero weights.
The enclosure is prepared once per immutable `SparseVibrationalHamiltonian`;
ordinary outward rounding padding is retained. No eigenvalue or HO row is
removed by this operation. For an ellipse `rho=exp(eta)`, the square-root
Gaussian satisfies

```
M <= sqrt(peak) * exp(R^2*sinh(eta)^2/(4*sigma^2))
epsilon_n <= 4*M*rho^(-n)/(rho-1)
|density_exact-density_computed| <= ||v_s||^2*epsilon_n*(2*sqrt(peak)+epsilon_n).
```

The interpolation estimate is the standard Bernstein-ellipse bound; see
[Trefethen's ATAP source](https://github.com/chebfun/ATAP/blob/development/chap12.m)
and the [Chebfun entire-function bounds](https://www.chebfun.org/examples/approx/EntireBound.html).
The implementation optimizes the ellipse parameter and selects a degree before
executing sparse matrix passes. It refuses a degree or work budget violation.
The analytic estimate is for polynomial approximation in exact arithmetic;
roundoff, finite-basis, potential, active-space and Gaussian-generator-threshold
errors are separate. This is not an interval-arithmetic certificate.

`SparseSpectatorObservable` evaluates the transformed initial strength using
`gaussian_number_moment` with zero occupation weights. Bessel's inequality gives
`sum_s ||v_s||^2 <= transformed_initial_norm`, including all spectator states.
Choosing one uniform density tolerance *per unit strength* therefore bounds
the sum of filter errors, rather than multiplying an arbitrary per-state error
by an unknown state count. The default bound is 1 s-1 on the total filter
contribution only; it does not qualify a molecular rate. The callbacks
`anharmonic`, `harmonic` and `filter_error_bound` share immutable model data and
an instance occupation cache, and can be used with SENTINEL sampling.

The batch API `sparse_gaussian_spectral_density_batch` allows distinct target
energies for its wavepacket columns. A compiled CSR/Clenshaw recurrence reuses
matrix passes, limits column count through the provider's `maximum_batch_size`,
and accepts an explicit `workers` count. Work accounting includes every active
column. The recurrence uses four scalar accumulators to reuse each CSR entry
across adjacent columns; two/three-column remainders are also unrolled, and a
single remainder uses a scalar sum. The original per-column CSR summation
order is preserved without fast-math, padded columns, or extra nonzero
products. Duplicate occupation rows are evaluated once and restored in input
order. The matrix and recurrence memory scale with sparse nonzeros and
`basis_size*batch_size`; no final eigenvector matrix is stored.

The optional `lanczos_gaussian_spectral_density` is experimental. It uses
selected eigenpairs of the small tridiagonal recurrence via
[SciPy eigh_tridiagonal](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh_tridiagonal.html).
Its successive-order differences are empirical estimates, not total error
bounds. It requires two stable checkpoints and refuses unconverged densities.
The present pyrone probes do not qualify Lanczos for production: the third
configuration fails that criterion even at 8,192 steps. The Chebyshev route
remains the default; no larger Lanczos calculation is submitted.

#### Cost of the packed sparse recurrence

`benchmarks/sati_4pyrone_composite/benchmark_sparse_sampling_speed.py` compares
the former and packed recurrences on identical physical FC wavepackets. On
the 28,622-function, 42k Hamiltonian, four contributions require 66.14 s with
the former method and 19.68 s with the packed method (both four workers, no
scalar cache hits, JIT compilation excluded). The one-time scaled-enclosure
preparation costs 1.25 s. Thus the measured ratio is 3.36 in repeated use,
or 3.16 including that preparation. The enclosure changes from
`[1428.2286, 81328.3238]` to `[3149.3219, 74428.2998] cm-1`, reducing the
polynomial degree from 11,690 to 10,413 under the same strength-based error
budget. Complete-contribution differences are at most `3.60e-10 s-1`.
These timings depend on batch size and hardware; they do not certify sampling
precision, finite-basis convergence, or the molecular rate.
