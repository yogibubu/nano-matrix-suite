# Common-reference probabilities, polyad assignment and parameter uncertainty

## What is shared

`matrix_trinity.spectroscopic_inference` uses the same finite Hermitian
Hamiltonian and assigned columns for frequencies and both endpoints of every
property matrix element. All acquired cubic terms, the curvilinear metric and
D1/D2/D3 property derivatives enter the PT2 contractions. Mechanical and
electrical terms are summed as amplitudes before squaring.

`transform_property_derivatives` changes every derivative index through an
explicit source-to-target coordinate map. A surface archived in dimensionless
source modes must first be related to its native coordinates: for source
frequencies omega, gamma = sqrt(omega * CM_PER_HARTREE) /
HESSIAN_EIGENVALUE_TO_CM. The new dimensionless displacement is M/gamma_new.
For a fixed native surface, oscillator normalization changes with the fitted
frequencies; the property derivatives are not PES scale factors.

`project_property_representation` accepts paired molecular coordinate and
physical property representations in the same group-operation order. The
finite-group Reynolds average and exact projector-diagonal zeros preserve
selection rules. Dense non-Abelian representations are allowed. The benchmark
obtains the Cartesian dipole actions from the existing molecular-symmetry
provider and matches them to the stored modal actions; it does not infer a
selection rule by deleting small property coefficients.

## Acquisition, reuse and batching

`SelectedTransitionWorkspace` caches bare order-zero/one/two moments on the
supplied occupation support. Hermiticity permits acquisition from the smaller
endpoint expansion. Assigned moments are contractions of these same cached
coefficients with the requested endpoint columns. Alternative roots therefore
do not require a new property calculation.

`BatchedSelectedTransitions` in `batched_transition_properties` traverses the
integer contraction algebra once for several mechanical fields and property
surfaces. Each point retains its own frequencies, tensor coefficients and
denominators. The support and direct resonance masks must coincide; otherwise
the API rejects the batch and the points must be partitioned by their masks.
No coefficient magnitude pruning is introduced. The existing rectilinear
GDV fundamental convention is included when its conditions apply.

Ordered quartic potential contributions are collected before normal ordering,
using the exact commutativity of coordinate factors. This is a sum over the
original tensor, not a replacement of its coefficients by symmetry averages.

Caches contain numerical arrays and bind the field, properties, support,
resonance mask and contraction source hashes. A repeated mixing/report step
reuses the acquired coefficients. It does not repeat the parameter fit.

## State frames and unresolved multiplets

`transport_result_eigenframes` first preserves a one-to-one reference overlap
assignment. Isolated states receive a common phase. Complete numerical-energy
degeneracies use a polar/SVD frame alignment; cross-block degeneracies can be
represented in an equivalent full block. Its eigenvector residual is checked.
This transports an existing eigenspace, without mixing resolved energies.
A complete partner/reference basis is required for a degenerate multiplet.

These frames matter when differentiating amplitudes: arbitrary independent
signs cancel in a rate, but not in a finite difference of transition moments.
The covariance layer therefore differentiates consistently transported moments.
Experimentally unresolved lines may be compared as sums of strengths or rates,
with their stated population and photon factors, rather than given a forced
individual assignment.

## Frequency and probability observations

`polyad_assignment_inference.compare_polyad_roots` exchanges a candidate root
with its existing owner. It never assigns one physical root to two labels.
Frequency combinations can represent fundamentals, hot-band spacings or other
linear energy differences. `AssignmentObservations` additionally accepts:

- `excitation_energy`, `gap`, `energy_combination`;
- `rate`, `strength`, `branching`, and logarithmic positive rates/strengths;
- hot/cold `rate_ratio`, `strength_ratio` and their logarithms;
- `absorption_area_ratio` with explicit hot/cold pair indices and temperature;
- `rate_sum` or `strength_sum` for a specified unresolved group.

Values and covariance must be in the selected observable coordinates. A full
observation covariance uses the shared `matrix_numerics` whitening. Redundant
normalized branching coordinates must be reduced to an independent set before
providing a positive-definite measurement covariance. To include cross
correlations between frequency and probability data, supply all their
selectors together in one `AssignmentObservations` object. The separate legacy
frequency/probability arguments describe independent measurement blocks.

The finite-temperature integrated absorption ratio contains the photon ratio
squared, the lower-state Boltzmann population ratio and the stimulated-emission
population-difference factors. It is not simply an Einstein-A ratio.
Statistical sums or multiplet weights must be supplied consistently for
unresolved experimental observations.

If probability measurements are absent, the reported inference is
`frequency_only`; predicted brightness remains a discriminator for future
comparison. Theoretical predictions are never filled into the observation
vector as experimental values. Assignment alternatives and conditional
parameter covariance remain separate; no averaging weights are invented.

## Correlated uncertainty

`infer_local_observable_uncertainty` propagates the full parameter covariance
through a common Jacobian, keeping frequency/rate/branch cross correlations.
`propagate_amplitude_quadrature` instead uses locally affine energies and
phase-aligned complex transition moments. Correlated Gaussian quadrature
applies the photon cube, absolute square and outgoing normalization exactly
on that local model. This preserves nonnegative rates and includes intensity
borrowing at a zero central amplitude. Its algebraic quadrature nodes do not
call the Hamiltonian or an electronic-structure program.

Uncertainty remains conditional on the fitted molecular field, parameter
covariance, state assignment, support and local resonance partition. One-sigma
energy/frame/mask probes are reported separately. A mask switch outside the
local differentiation neighborhood is flagged; it is not silently treated as
an independently qualified global confidence interval. Property acquisition
or force-field model errors are not estimated by parameter covariance.

## Reproducing the saved naphthalene example

The three generic drivers are:

```sh
python benchmarks/gvpt2_rates/infer_scaled_transitions.py \
  --fit-directory FIT --output RESULTS
python benchmarks/gvpt2_rates/batch_scaled_transition_uncertainty.py \
  --fit-directory FIT --output RESULTS
python benchmarks/gvpt2_rates/report_scaled_transition_inference.py \
  --fit-directory FIT --output RESULTS
```

The last command optionally accepts `--probability-observations measurements.json`:

```json
{
  "values": [0.8],
  "covariance": [[0.01]],
  "selectors": [["strength_ratio", 1, 0]]
}
```

This is an input-format illustration, not a naphthalene measurement. Pair
indices refer to the archived explicit transition inventory. The current
molecular example has four independent PES factors, nine assigned hot bands,
57 selected rates, six lower endpoints and a 370-product reference. Branching
is conditional on those endpoints; a full radiative lifetime requires a
complete inventory.
