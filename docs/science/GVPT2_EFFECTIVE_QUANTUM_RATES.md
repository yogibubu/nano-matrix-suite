# Common GVPT2 energies and transition probabilities

This implementation learns one explicit effective-quantum-number map from
GVPT2 energies and resolved spontaneous electric-dipole rates, A in s^-1.
It does not substitute HDC energies, use integrated spectral intensities as
targets, or launch new electronic-structure calculations.

## Reference acquisition

```python
from matrix_trinity import gvpt2_rate_reference, fit_gvpt2_rate_model

# result, field and dipole come from one existing TRINITY GVPT2 calculation.
# pairs indexes result.states. Supply each unordered endpoint pair once.
# allowed is an explicit boolean mask from the molecular symmetry provider.
reference = gvpt2_rate_reference(
    result, field, dipole, pairs,
    coordinate_id="my-common-modal-frame",
    allowed=allowed,
    sectors=state_symmetry_labels,
    branches=tracked_branch_labels,
    provenance={"field_id": "my-force-and-property-field"},
)
reference.save("gvpt2-rate-reference.json")
model = fit_gvpt2_rate_model(reference)
model.save("effective-quantum-rates.json")
```

The adapter reuses the existing algebraic second-order property contraction
for any included initial state. Both endpoint mixtures use the same assigned
polyad columns as the reference energies. Sparse column lists and a common
contraction cache avoid a global dense mixing matrix and repeated field
modalization. Rates use the existing SI Einstein-A conversion. The zero-point
origin is that of the supplied energy table; the native adapter supplies
excitation energies relative to the GVPT2 ground state.

Symmetry labels are opaque identifiers, not inferred parity signs. Masks may
therefore encode non-Abelian selection rules supplied by ORACLE or another
symmetry owner. The table represents resolved states, not degeneracy-averaged
bands. Independent reference tables at several geometries must first have
consistent modes, branch labels and resonance spaces; concatenation alone is
not a continuation algorithm.

## Model and joint fitting

Integer occupations, symmetry and branch identify each state. Effective
numbers are predictive polynomial features, not expectation values and not
an alternative counting grid. Each component contains the integer occupation,
a falling-quadratic correction, selected pair products, and calibrated
symmetry/branch offsets. The lowest reference state's category anchors those
offsets. Energies are quadratic in the effective numbers. Rate families are
identified by the occupation shift up to reversal and the unordered symmetry
pair. They share the same learned effective numbers as the energies.

For each family, the model evaluates

    A(a -> b) = max(Ea-Eb, 0)^3 F(na,nb) r_family p_family(qa,qb)^2.

F is the exact symmetric harmonic ladder factor, a product of max!/min!
ratios. r_family carries the units and scale of the calibrated rate. The
polynomial p uses the midpoint of the effective numbers; optional quadratic
terms include squared endpoint differences. Thus the reduced expression is
invariant under exchanging endpoints and A is nonnegative. The caller's
symmetry mask makes forbidden channels exactly zero. Rates are not constrained
to be at most one: branching probabilities are obtained by normalization.

The joint least-squares residual contains scaled energy errors and log1p rate
errors. A shared analytic Jacobian includes the dependence of the cubed
frequency factor on fitted energies. A positive rate floor sets absolute fit
precision for zero/weak rates; it never removes transitions. Tikhonov terms
anchor the effective-number map and coefficient initialization. All controls,
design ranks, zero-only families and reference provenance are stored.
Parameter and workspace budgets reject oversized dense fits explicitly.

```bash
python scripts/fit_gvpt2_rates.py \
  --reference gvpt2-rate-reference.json \
  --model effective-quantum-rates.json \
  --report effective-quantum-fit-report.json
```

Optional `--controls controls.json` forwards explicit controls such as
`rate_degree`, `mode_pairs`, `energy_tolerance_cm`, `rate_log_tolerance`,
`max_nfev` and workspace limits. The model schema is
`matrix.trinity.gvpt2-effective-quantum-rates.v1`.

## Prediction and cascades

```python
energies = model.energies(occupations, sectors=sectors, branches=branches)
channels = model.cascade_channels(
    occupations, endpoint_pairs, allowed=allowed,
    sectors=sectors, branches=branches,
    complete_radiative_endpoints=False,
)
A = channels["rates_s_inverse"]
p = channels["branching_probabilities"]
```

Branches are conditional on the listed endpoints. Full radiative lifetimes
are returned only when the caller explicitly asserts endpoint completeness.
States with zero listed total rate have zero outgoing probabilities; a
complete radiatively dark state has infinite radiative lifetime. Unknown
allowed rate families, unknown branch categories and states outside the
calibration envelope raise rather than silently extrapolating. Explicit
`allow_extrapolation=True` overrides the occupation envelope only.

## Scope of this implementation

The fit, reference adapter, rate prediction, conditional branching and JSON
artifacts are implemented. No molecular fit, numerical regression or held-out
qualification has been executed for this version. Optimizer convergence and
the sampled occupation envelope are not physical-domain certificates.

## Wang--Landau connection

```python
# inverse_temperatures = h*c*100/(k_B*T), in cm.
# With a single calibrated category, the default domain is the finite fitted
# occupation box intersected with the fitted maximum total occupation.
result = model.sample_wang_landau(
    inverse_temperatures=beta_cm,
    ladders=8,
    adaptation_steps=2_000_000,
    measurement_steps=1_000_000,
)
checkpoint = result.checkpoint
# measurement_steps is the desired cumulative frozen budget when resuming.
continued = model.sample_wang_landau(
    inverse_temperatures=beta_cm,
    ladders=8,
    measurement_steps=2_000_000,
    resume=checkpoint,
)
```

The corresponding SENTINEL entry point is
`matrix_sentinel.sample_effective_quantum_wang_landau(model, ...)`.
It requires SENTINEL's existing `cpu` extra (Numba). The new parallel compiled
kernel evaluates the complete nonlinear E(q(n), symmetry, branch) for every
proposal. It does not substitute effective X coefficients into the legacy
integer X/Y kernel. No state list is enumerated or diagonalized during the walk.

For multiple calibrated categories, `category_domains` is mandatory: category
membership is physical input, not an assumed degeneracy. Its keys are calibrated
`(symmetry, branch)` tuples; values can specify `minimum_occupations`,
`maximum_occupations`, `max_total_quanta`, and optional `congruences`:

```python
category_domains = {
    (symmetry_label, branch_label): {
        "maximum_occupations": mode_caps,
        "max_total_quanta": total_cap,
        "congruences": [{
            "coefficients": parity_coefficients,
            "modulus": 2,
            "residue": required_parity,
        }],
    },
    # Add other physically distinct resolved categories with their own domains.
}
result = model.sample_wang_landau(
    inverse_temperatures=beta_cm, category_domains=category_domains,
)
```

A congruence means `dot(coefficients, n) % modulus == residue`. These integer
constraints do not assume an Abelian molecular group: category identities are
opaque labels of resolved states, supplied by the symmetry/branch owner. Every
included resolved state has weight one. Do not represent unresolved multiplets
by duplicating an occupation in arbitrary categories. Domain declaration and
coverage of the intended physical states remain the caller's responsibility.

An exact dynamic-programming count over integer occupations and constraint
residues normalizes the frozen WHAM density. `maximum_dp_states` bounds its
workspace. The algorithm never needs an isolated ground bin, and interleaved
category spectra and negative reference energy offsets are supported. A
conservative polynomial interval encloses the entire declared finite domain;
there is no energy truncation or artificial monotonic continuation. This is
finite-domain coverage, not a physical validity certificate at high excitation.
Occupation extrapolation requires `allow_extrapolation=True`.

Symmetric local occupation moves and category moves are mixed with independent
uniform proposals on a common occupation simplex and category set. The latter
provide reachability across domains disconnected under local parity moves.
`global_proposal_probability` controls this mixture. Independent ladders and
window replicas run in parallel; exchanges carry occupations, category and
energy together. The default is one broad window; `window_bins` requests
overlapping windows. Empty or hard-to-seed windows raise rather than inventing
support. Sparse physical domains may require more `seed_attempts`.

Frozen property callbacks receive explicit state labels:

```python
def rate_observable(occupations, *, sectors, branches):
    # Build the desired endpoint channels using these same resolved labels,
    # call model.rates/cascade_channels, and return one row per sampled state.
    return molecular_rate_summary(occupations, sectors, branches)

result = model.sample_wang_landau(
    inverse_temperatures=beta_cm,
    observables={"emission": rate_observable},
)
```

Callbacks are evaluated only after adaptation and burn-in, at frozen block
boundaries. Model/domain/algorithm signatures protect checkpoint reuse; rate
coefficients and coordinate identity are included. Keep callback definitions
unchanged when resuming frozen measurements. Diagnostics separate adaptation,
measurement, independent-ladder errors, finite-domain normalization, and
unqualified physical extrapolation. Small standard errors alone do not prove
that every rare state has been visited. Existing HDC thermal evidence remains
historical baseline evidence, not validation of the new GVPT2 sampler.

The compiled connection has passed exact-enumeration regressions on finite
nonlinear domains, including interleaved symmetry/branch spectra with parity
constraints, a nonmonotone energy model with a negative origin, within-bin
emission-rate observations, model serialization, and bitwise checkpoint reuse
at block boundaries. Three existing X/Y REWL tests also pass. The numerical
report is `docs/science/gvpt2_effective_rewl_regression.json`, and the new tests
are `tests/test_matrix_gvpt2_effective_rewl.py`. These are numerical algorithm
regressions on synthetic domains; no molecular fit or new molecular
Wang--Landau application is implied.

## Stable calibration-only model selection

`fit_selected_gvpt2_rate_model(calibration_reference)` selects a stable model
without reading the caller's external test table. It uses internal whole-state
folds, retains zero/pure-occupation anchors and a witness edge per family,
and jointly scores energy, aggregate rate and conditional branching errors.
All candidates fix the zero-occupation ground energy to its reference value
and bound latent parameters to [-1, 1]. These numerical deformation bounds
are explicit controls, not a resonance-selection criterion.

The default candidates compare linear and quadratic rate bases with latent
Tikhonov strength 100 and rate-coefficient strengths 0.1 or 10. Three-fold
selection uses energy/rate/branching scales of 5 cm^-1, 0.1 and 0.05. They
specify the calibration objective, not demonstrated physical accuracy.
The selected controls, every fold score and unsuccessful candidate fits are
saved in the ordinary model artifact. The existing compiled sampler and rate
prediction interfaces remain applicable.

```python
from matrix_trinity import fit_selected_gvpt2_rate_model
model = fit_selected_gvpt2_rate_model(calibration_reference)
```

The command-line equivalent is `scripts/fit_gvpt2_rates.py --select-model`
with the usual `--reference` and `--model` arguments. Individual fits also
accept `anchor_ground_energy=True` and `latent_parameter_bound=1.0`.
Legacy fits retain their previous defaults unless these controls are requested.

On the existing H2CO external split, internal selection picks the regularized
linear model. Held-out energy RMS improves from 35.45 to 28.13 cm^-1,
aggregate rate error from 51.98% to 46.50%, and mean branching total variation
from 0.15155 to 0.11733. The ground origin is exact. This is partial improvement;
the model is not yet qualified for accurate transition prediction over the
whole four-quanta domain. The external split was reused for comparison after
selection; these are development results rather than a fresh blind test.

## Conditional positive rate kernels

`fit_conditional_quantum_rates(calibration, base_model=stable_model)` retains
exactly the common energy function and learns a more flexible conditional rate
map. Its shared state descriptors are `(n/scales, q(n)/scales)`; transition
features are their symmetric endpoint midpoint. For each calibrated family,

    A(a -> b) = max(Ea-Eb,0)^3 * F(na,nb) * exp(g_family(xab)),
    g_family(x) = linear_trend(x) + sum_j alpha_j exp(-0.5 sum_i ((x_i-center_ji)/length_i)^2).

The length per coordinate and smoothing are learned by restricted marginal
likelihood using calibration data only, including an explicit linear trend.
The prediction consists of algebraic functions of integer/effective occupations;
no spectral diagonalization is needed. This is a second conditional calibration
stage, rather than a new simultaneous energy/rate refit. It avoids increasing
the global polynomial degree and retains the same fitted photon gaps.

```python
from matrix_trinity import fit_conditional_quantum_rates, ConditionalQuantumRateModel
model = fit_conditional_quantum_rates(calibration, base_model=stable_model)
model.save("conditional-rates.json")
loaded = ConditionalQuantumRateModel.load("conditional-rates.json")
```

The CLI supports `--conditional-rates`; without a supplied base, the API/CLI
constructs it with calibration-only stable model selection. The artifact schema
is `matrix.trinity.gvpt2-conditional-rates.v1`. The sampler accepts both schemas
and binds the conditional head fingerprint into its checkpoint signature.
Existing plain-model checkpoint signatures remain unchanged. Energies are still
evaluated by the compiled parallel occupation kernel; frozen rate callbacks use
the conditional model. Kernel coefficients are immutable, prediction batches
bound temporary distance matrices, and family/workspace budgets reject oversized
fits. Likelihood convergence and coordinate scales are recorded independently
of physical accuracy. This code does not supply physical uncertainty estimates.

Masks enforce exact symmetry zeros; allowed zeros are represented to the declared
positive rate floor. Unknown families still raise. The reduced expression is
unchanged on endpoint reversal, and upward spontaneous rates vanish. Conditional
branching and endpoint-completeness rules are inherited from the base API.

On the existing H2CO development split, the general conditional model lowers
held-out aggregate rate error from 46.50% to 29.69%, with energy RMS unchanged
at 28.13 cm^-1 and mean branching total variation 0.11646. Calibration aggregate
rate error is 9.48%. Exact finite-domain selected-channel thermal means differ
from the GVPT2 reference by -0.73%, -2.37% and -3.30% at 1500, 2000 and 2500 K,
respectively. These are comparisons on the same four-quanta support and reused
development split, not a fresh blind or experimental validation. The rate model
remains insufficiently accurate for all individual transitions.

`benchmarks/gvpt2_rates/improve_conditional_rates.py` reproduces fitting,
serialization and development metrics from saved generic calibration/model
artifacts. The report and saved model are under the manuscript's
`numerical_evidence/gvpt2_h2co/conditional_rates/` directory. Exploratory kernel
reports are retained there separately from the adopted implementation.

## Accuracy of individual transitions

`fit_transitionwise_quantum_rates(calibration, base_model=stable_model)` chooses
the positive response separately for each occupation-change/symmetry family.
It compares a logarithmic reduced-rate response with a normalized square-root
response. The latter predicts

    A(a -> b) = max(Ea-Eb,0)^3 * F(na,nb) * scale_family * g_family(xab)^2.

The square-root response is an auxiliary regression variable; it is not a
signed dipole amplitude and does not assign wavefunction phases. Both choices
retain nonnegative rates, symmetric reduced endpoint dependence, explicit
selection-rule masks and the same base energy/effective-number function.
The saved conditional-model schema accepts either response and preserves
legacy log-response artifacts.

Three internal whole-state folds compare individual transition errors: the
score weights mean symmetric relative error by 0.5, its 90th percentile by
0.25, and aggregate rate error by 0.25. Ground/pure-occupation anchors remain
in every fold. Sparse families fall back explicitly to the previous log head.
This is conditional validation with the supplied base energy model fixed;
it is not a nested refit of that base. The external comparison table is never
used to select a response. Candidate/fold scores and sparse fallbacks are
recorded per family. Kernel bounds and workspace controls remain explicit.

```python
from matrix_trinity import fit_transitionwise_quantum_rates
model = fit_transitionwise_quantum_rates(calibration, base_model=stable_model)
```

The CLI flag is `--transitionwise`. The returned object is a
`ConditionalQuantumRateModel`, so existing save/load, branching and sampler
interfaces are retained, and the checkpoint identity includes the response
choice and coefficients.

On the same H2CO development comparison (157 excluded transition pairs), all
six families independently select the square-root response using calibration
folds. Relative median error drops from 31.22% to 17.51%; the fraction within
25% error rises from 42.68% to 56.69%, and within 10% from 26.75% to 38.85%.
Aggregate rate error drops from 29.69% to 23.62%. The 90th percentile remains
large: 91.26%, versus 98.96% previously. The mean branching variation is
0.11469, with unchanged energy RMS 28.13 cm^-1. This is an improvement on a
reused development split, not qualification of every transition or a fresh
blind validation. The remaining tail errors are retained in the report.

`benchmarks/gvpt2_rates/improve_individual_transitions.py` reproduces fitting,
serialization and the individual-error distribution. The frozen artifacts are
in the manuscript's `numerical_evidence/gvpt2_h2co/transitionwise_rates/`.

## Exact-low hybrid and generalized energy regression

The hybrid retains supplied resolved GVPT2 energies and listed downward rates
when both endpoints have at most `exact_quanta` total integer quanta (default
2). Above this domain, a conditional rate kernel uses a generalized energy map:

    E(n,s,b) = E_base(q(n,s,b)) + sum_p c[p,s,b] product_i (n_i/scale_i)^p_i.

The correction contains all monomials through a configurable total degree.
Default candidates have degrees 2, 3 and 4, with positive ridge penalties
1e-6, 0.001, 0.1 and 10. Three internal whole-state folds select the degree and
penalty using energy errors above the exact domain. Low states and a category
witness remain in every fit. Selection is conditional on the already fitted
base map, not a nested validation of the base. Category-specific coefficient
blocks preserve explicitly supplied symmetry and branch identities. The
correction degree is distinct from the degree of the composed base energy in
integer occupations. Terms and workspace have explicit budgets; a high-degree
fit exceeding them raises before matrix construction. No higher-degree
extrapolation beyond the declared occupation envelope is enabled implicitly.

After energy fitting, rate kernels are calibrated with the new energy gaps.
Thus the cubic photon-frequency factor, rates, branching and thermal sampling
all refer to the same energy map. At low quanta both the energy and the stored
Einstein coefficient are reproduced exactly. "Exact" here refers to supplied
GVPT2 data, not experimental accuracy. Unknown allowed low pairs raise a
reference-required error; a missing pair is never filled with a zero or a
kernel prediction. Exact zeros follow the explicit selection mask. Supplying
one-quantum lowering transitions does not supply overtone or combination rates.

```python
from matrix_trinity import (
    GVPT2RateReference, fit_hybrid_quantum_rates, HybridQuantumRateModel,
)
reference = GVPT2RateReference.load("calibration_with_low_states.json")
model = fit_hybrid_quantum_rates(
    reference, exact_quanta=2,
    energy_controls={"degrees": [2, 3, 4], "penalties": [1e-6, .001, .1, 10.]},
)
model.save("hybrid.json")
model = HybridQuantumRateModel.load("hybrid.json")
```

The equivalent CLI flag is `scripts/fit_gvpt2_rates.py --hybrid`, with
`--reference`, `--model` and optional `--controls` JSON. Artifacts use
`matrix.trinity.gvpt2-hybrid-rates.v1` and embed the polynomial energy,
the exact-low reference, fitted rate heads and calibration decisions.
The polynomial model can be saved separately as
`matrix.trinity.gvpt2-polynomial-energy.v1`; rates require an attached
conditional model.

SENTINEL evaluates the polynomial correction and exact-low energy cache in its
compiled parallel proposal kernel, including seed generation and checkpoint
validation. A combinatorial occupation rank indexes the low cache. Before
sampling, a generating-function count checks that every low state admitted by
the specified category/congruence domain has an energy. The conservative energy
enclosure includes both polynomial and exact values. The checkpoint signature
includes energy corrections, low values and the hybrid rate artifact; legacy
plain-model signatures remain unchanged. Integer state counting is unchanged.

On the reused H2CO development split, supplying the low domain gives 28 exact
states and 42 exact listed rates. The remaining evaluation contains 136 pairs
touching excluded high states. On this **same high subset**, the previous kernel
and hybrid have median relative errors 20.08% and 19.72%, aggregate rate errors
24.32% and 24.56%, and 90th-percentile errors 96.03% and 95.72%, respectively.
Internal energy selection chooses a degree-2 correction. Higher-degree
candidates therefore do not provide a demonstrated predictive gain here.
No exact-low pair is counted in these prediction metrics. The hybrid improves
low-domain fidelity by construction; substantial high-transition errors remain.
This is a development comparison using an already examined split.

`benchmarks/gvpt2_rates/improve_hybrid_rates.py` reproduces this comparison and
save/load, exact-low and compiled-energy checks. The optional `--sampler-smoke`
checks integration using a short frozen zero-bias trajectory; its relaxed
modification target is only a diagnostic and does not qualify WL convergence.
Artifacts are under `numerical_evidence/gvpt2_h2co/hybrid_rates_q2/`.

Thermal weighting is reported separately from per-transition validation by
`benchmarks/gvpt2_rates/evaluate_hybrid_thermal.py`. On the available four-quanta
support, exact low pairs carry 99.46%, 83.45% and 59.45% of the listed equilibrium
emission rate at 500, 1000 and 1500 K. The population-weighted absolute rate error
`sum_ab p_a |A_model-A_ref| / sum_ab p_a A_ref` changes as follows:

| T (K) | Previous kernel | Exact-low hybrid |
| --- | --- | --- |
| 500 | 2.53% | 0.051% |
| 1000 | 5.59% | 1.26% |
| 1500 | 8.15% | 3.37% |

These operational comparisons include exact calibration data and all listed
channels on the same finite support. They quantify their relative weight, not
independent prediction accuracy or convergence of a complete thermal spectrum.
Nonthermal cascades need the actual evolving initial-state populations.

### Exact window around an initial energy

`with_exact_energy_window` retains a supplied GVPT2 block around a chosen initial
energy, independently of total occupation. It also retains the final-state
energies and exact listed outgoing rates of that block. Thus a radiative jump
to a low state outside the initial window keeps its reference energy gap and
rate. Kernel predictions describe the remaining inventory.

```python
from matrix_trinity import with_exact_energy_window
local_model = with_exact_energy_window(
    model, reference, initial_energy_cm=5000., half_width_cm=250.,
    maximum_exact_states=512, maximum_exact_pairs=10000,
)
local_model.save("hybrid_initial_window.json")
```

The window energy uses the reference table's origin and cm^-1 units. This
operation attaches existing results and does not launch calculations. A missing
or empty window requires further reference acquisition. Budgets bound the
endpoint-inclusive block. States added as exact references must be removed from
any prediction-validation set. A new window replaces the previous optional
window and preserves the exact-low domain. The saved artifact records its
center, width, source states and endpoint/transition counts. Coverage refers to
the supplied inventory; physical completeness requires the reference calculation
to cover that interval and its radiative channels.

The compiled sampler evaluates additional exact energies by binary lookup in a
lexicographically ordered resolved-state table, rather than allocating a dense
high-energy occupation grid. The energy enclosure and checkpoint identity
include this table. `benchmarks/gvpt2_rates/check_exact_energy_window.py` checks
window retention, endpoint rates, serialization and compiled/Python agreement
without counting the attached reference data as predictions.

## Deterministic cascade qualification

`solve_downward_cascade(energies_cm, pairs, rates_s_inverse, initial_population)`
propagates the explicit resolved rate graph. An energy-ordered visit recurrence
gives integrated residence times and emitted photon yields. Absorbing states
retain their population and residual energy. A sparse BDF master-equation
solution supplies mean energy versus time and the time to lose 90% of the
eventually emitted energy. The mean absorption time is the sum of transient
residence times. Every edge uses its own energy gap, so energy conservation is
checked before any presentation broadening. The solver validates distinct
endpoints, nonnegative finite rates, probability conservation and positivity.

`benchmarks/gvpt2_rates/qualify_hybrid_cascade.py` compares a fixed uniform
preparation of the 16 reference states at 5000 ± 250 cm^-1 with two hybrid
windows: ±250 and ±500 cm^-1. The support and all 504 listed radiative channels
remain identical. The mean initial energy is 5028.187 cm^-1. Reference mean
absorption time is 1.400097 s and 90-percent cooling time is 1.462548 s.
The hybrids give 1.401499 and 1.469943 s: deviations of 0.1001% and 0.5056%.
The maximum mean-energy curve difference is 0.0828% of the initial energy.
Both hybrid windows yield the same observables. With 10 cm^-1 Gaussian FWHM,
the integrated photon-spectrum relative L1 difference is 1.8577%.

Exact pairs account for 87.27% of reference photons and 89.12% of radiated
energy. The residual contribution comes from intermediate states outside the
initial window and above the exact-low domain. Broadening the initial window
alone acquires no additional relevant exact rates on these trajectories.
Probability and emitted energy are conserved to numerical precision; each
cascade emits 3.4375 photons on average. This photon count also reflects the
one-quantum inventory used here and is a consistency result, not an independent
accuracy measure. The optional diagnostic 1% criterion is met for cooling,
but not for the spectrum; it is retained unchanged in the numerical report.

These are selected-channel finite-domain cascades calibrated to the same GVPT2
inventory, not an experimental comparison or proof of complete radiative
coverage. The outcome supports percent-level integrated observables in this
example despite larger errors in individual high-state predictions. Numerical
results, the two model artifacts and a spectrum/cooling figure are retained in
`numerical_evidence/gvpt2_h2co/hybrid_cascade/` in the manuscript repository.

### Exact-prefix probability frontier

`refine_exact_cascade_reference(model, reference, initial_population,
maximum_unresolved_probability=.001)` acquires intermediate sources according
to their first-hit population. Propagate the preparation only through sources
whose complete listed outgoing rate set is acquired. Treat an unresolved
source as absorbing and rank those first-hit probabilities. Acquire all listed
outgoing rates of the largest frontier source, preserve final-state energies,
and repeat. Unknown outgoing rate values and their fitting errors are not used
for selection. The adapter retrieves acquired values from the supplied GVPT2
table; it does not launch new calculations.

The remaining frontier mass bounds the probability that a trajectory ever
requires the kernel on this explicitly supplied graph. It is not a bound on
waiting-time error after such an event. Acquisition has source/state/pair
budgets and raises on a budget failure. Initial preparation, every acquired
source and the successive frontier probabilities are recorded. Reference
identities, known energies and known rates must remain consistent.

On the same formaldehyde preparation, the initial frontier probability is
0.4375. Eight automatically selected intermediate sources add 15 rates and
reduce this probability to zero. The resulting 92 exact pairs cover all
reachable paths in the supplied graph; spectrum and cooling curves coincide
with GVPT2 to numerical precision. The other 412 pairs retain their kernel
representation. This is targeted reference acquisition, not a new prediction
accuracy claim for the unvisited domain. The benchmark retains the two original
window comparisons and adds this third model with unchanged 1% diagnostic
criteria, which it now satisfies.
