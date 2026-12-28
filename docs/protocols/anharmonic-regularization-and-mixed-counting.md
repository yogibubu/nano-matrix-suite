# Shared anharmonic regularization and mixed GVPT2/HDCPT2 counting

## Three separate operations

1. **Transverse resonances:** HDCPT2 gives a finite scalar excitation model;
   small GVPT2 polyads can instead be diagonalized at low excitation.
2. **Remote potential:** Gaussian/Morse-like or protected exponential completion
   changes the extrapolated PES while preserving its local four-jet.
3. **Sampling domain:** certify positive occupation increments for the remaining
   energy model, including cross terms. This is an additional check, not the
   potential regularizer itself.

The shared public API is `matrix_gf.regularization`. The puckering DVR's
historical Handy-Gaussian and Handy-Morse functions now delegate to it.
ARCHITECT's existing protected native coupling completion motivated the
multidimensional protected form; its native implementation is retained.

## General potential API

```python
from matrix_gf import RegularizedQuarticPotential

potential = RegularizedQuarticPotential(
    hessian=F2, cubic=F3, quartic=F4,
    radius=3.0, metric=coordinate_scaling_metric,
    damping_power=3, wall_strength=0.0, wall_degree=8,
    constant=Eref, linear=F1,
)
energy, gradient, hessian = potential.energy_gradient_hessian(q)
print(potential.metadata())
```

All tensors, coordinates, radii and energy units must be consistent. The metric
is positive definite and defines a dimensionless displacement norm. The API
accepts any finite dimension; tensors must be complete and symmetric.

With `a=q.T M q / R^2`, the completion is

`Vreg = Vref + F1.q + F2[q,q]/2 + exp(-a^p)*(F3[q,q,q]/6 + F4[q,q,q,q]/24) + W*a^(d/2)`.

`p=1` is Gaussian; `p=3` matches the protected super-Gaussian mechanism used
by ARCHITECT. The first change to a cubic term has order `3+2p`; every p>=1
preserves all derivatives through order four. The optional wall has even
`d>=6` and also preserves those derivatives. Positive quadratic parent plus
bounded damped corrections is mathematically confining. A positive wall
makes the polynomial parent confining, too. None of these statements proves
absence of intermediate extra minima or a physically correct remote PES.
Parameters must be recorded and varied in a model sensitivity study.

The shared functions `handy_gaussian_derivative_potential(q,F2,F4,beta)` and
`handy_morse_derivative_potential(q,F2,F3,F4)` preserve the resident derivative
model formulas. The Gaussian requires zero cubic for a complete matched jet.
The Morse form can still have a negative leading tail: the level-table
adapter rejects that case. A polynomial wall alone must not be used to claim
it dominates a negative exponential asymptote.

## Regularized diagonal levels

```python
from matrix_kinetics import regularized_mode_levels

record = regularized_mode_levels(
    omega_cm, F3iii_cm, F4iiii_cm,
    max_quanta=12, model='protected-gaussian', damping_radius=3.0,
    wall_scale=6.0, wall_height_cm=10000., wall_degree=8,
    half_width=9.0, grid_points=260,
    fundamental_anchor_cm=nu_hdc_cm,
)
levels = record['excitation_levels_cm']
```

This uses a sine DVR with kinetic energy `omega*p^2/2`. Grid/box convergence
must be checked at fixed potential parameters: changing the box must not
change the wall scale. The optional fundamental anchor adds
`n*(nu_hdc - DVR_excitation[1])` to the diagonal excitation table. This is an
explicit hybrid modeling choice; it is not an assertion that variational
high levels equal HDCPT2. The table must remain strictly increasing. The
absolute perturbative ZPE is never replaced by the DVR ground energy.

The resulting high occupation model is

`Ehigh(n)=E0_PT + sum_i levels_i[n_i] + sum_(i<j) X_HDC[i,j]*n_i*n_j`,

plus an explicitly supplied falling-factorial Y term if present. The old
quadratic **diagonal** X terms are replaced, not added again. Cross terms can
still require a finite certified domain.

## Mixed low GVPT2 / high HDC model

```python
from matrix_kinetics import mixed_from_gvpt2, mixed_transverse_partition

model = mixed_from_gvpt2(
    hdc_energy_model, gvpt2_result,
    low_max_total_quanta=1, max_total_quanta=10,
    mode_levels_cm=regularized_tables,  # or None for the anchor polynomial
)
exact = mixed_transverse_partition(model, [100., 300., 600., 1000.])
wl = mixed_transverse_partition(
    model, [100., 300., 600., 1000.], method='wang_landau', replicas=3,
    sampling_controls={'steps': 250000, 'walkers': 2, 'energy_bins': 48},
)
```

Use the same modal coordinate convention for the supplied GVPT2 and HDC
models. Selection closes over every included GVPT2 block: if a low state
belongs to a polyad, replace all basis states in that polyad. A selected
block touching the GVPT2 model-space boundary is rejected; enlarge the
spectral calculation and check the selected eigenvalues and support.
The low basis and its replacing eigenvalue list have identical cardinality.
The ground anchor remains `hdc_energy_model.zero_point_cm`, supplied from
resonance-free ground-only perturbation theory.

No diagonalization occurs in a Wang-Landau move. The compiled CPU float64
walk uses the analytic high-model occupations on the entire certified domain
for connectivity. Its thermal moments multiply by the indicator that the
state is outside the replaced low sector. The exact low spectral sum is
added afterwards. This avoids both double counting and subtracting noisy
partition estimates at low temperature. The DOS still counts the whole
auxiliary domain and uses its exact combinatorial normalization.

The current mixed moment option supports CPU float64, with independent
walkers and replicas. GPU mixed moments are explicitly unsupported. Models
are evaluated at a fixed reactive action; a kinetics owner must supply the
consistent action-dependent fields and low spectra before canonical action
integration. Reactive action is never an integer occupation.

## Domain certificate

For the quadratic occupation polynomial with fundamentals nu and X, complete
shells `sum(n)<=N` are admitted only when a sufficient lower bound on every
increment is positive. One bound used by the implementation is

`Li(N) = nu_i + (N-1)*min(0,2*Xii) + (N-1)*min(0,min_(j!=i) Xij)`.

For diagonal mode tables, replace the first two terms by the minimum
successive table spacing up to N. The Y contribution adds its conservative
nonpositive falling-factorial increment bound. This certificate is sufficient,
not necessary: failure means the requested domain is not certified. The mixed
API rejects it rather than silently reducing the thermodynamic domain.
A cutoff in quanta is therefore a sampling safeguard; Gaussian completion
is the distinct modification of the high-excitation potential.

## Numerical evidence

- Shared-potential, mixed-model and existing integer-WL tests are recorded in
  `docs/reports/clary_applications_20261024/mixed_regularization_validation.xml`.
- `validate_mixed_molecular_transverse.py` uses the CBE2009 H+CH4 constrained
  three-mode internal transverse field, including actual GVPT2 polyad closure,
  larger low bases, diagonal DVR grid refinement, domain 8 versus 10, and WL
  versus exact enumeration. This is not a qualified full molecular rate.
- `reduced_molecular_models.py` compares 2D/4D Cartesian/internal models for
  H+CH4, D+CH4 and H+C2H6. These are intrinsic frozen-bath Eckart-slice models;
  a 4D calculation is not a full-dimensional accuracy reference.

## Numerical evidence and qualification

The focused regression now passes 296 tests. On a three-mode internal
H + CH4 transverse field, regularized diagonal tables extend a polynomial
domain certified only through occupation two to a certified occupation-ten
test (286 states). Parallel sampling agrees with enumeration within 0.1602%
over 100–1000 K. Enlarging the low GVPT2 provider basis leaves the selected
polyads unchanged; extending the total domain eight to ten changes log Q by
less than 5e-7. Moving the low-sector seed from one to two changes Q by 4.64%
at 1000 K, so the crossover remains a model uncertainty. These are fixed-action
transverse partition tests, not completed molecular rates.

Detailed formulas and controls are in `docs/papers/sct_sctst_SI.tex`;
`docs/papers/sct_sctst_draft.tex` gives the literature context and results.
The regularization must not be used to hide a negative transverse mode:
the H2CO correction uses automatic SMITH coordinates built at the saddle
with a common Cs channel contract, yielding positive transverse modes at all
ten sampled geometries. The earlier hand-written-chart result is superseded.
See `reaction-channel-symmetry.md` for the declarative tool input.

## Shared implementation after the thermochemistry refactor

The tools now delegate to the same public components; these are implementations,
not a registry of otherwise separate copies.

- `matrix_trinity.matched_partition_moments` is the harmonic-cone tail kernel
  extracted from SONIC's `matched_spt`. SONIC itself calls this shared function.
- `matrix_trinity.matched_occupation_partition` applies that same kernel to an
  explicit occupation-energy provider, including a fixed-action SCTST provider
  and optional higher occupation terms. Boundary frequencies are actual level
  differences, not the equilibrium harmonic frequencies. Its explicit-state
  budget and unqualified tail accuracy are returned separately.
- `matrix_trinity.MixedTransverseModel`, `mixed_from_gvpt2` and
  `mixed_transverse_partition` own the existing mixed low/high count. The old
  KINETICS imports refer to those same objects, preserving existing clients.
- `matrix_dvr.regularized_transverse_potential` and `regularized_mode_levels`
  own the resident regularized spectrum implementation. The original KINETICS
  functions delegate to them with their original argument signatures.
- `matrix_rovib.convolve_discrete_levels` owns the existing discrete-spectrum
  convolution, generalized to SAM, LAM, rotations and joint LAM-rotation spectra.
  TRINITY's `convolve_hdc_rotational_levels` delegates to it. Canonical moments
  use exact discrete energies; the histogram retains the original linear
  deposition scheme and its finite-bin approximation.
- `matrix_thermo.statistical_thermo` consumes SONIC, WL and convolved statistical
  results. `thermo_pipeline(..., statistical_states=result)` and
  `run_thermo_on_xyzin(..., statistical_states=result)` use those results rather
  than replacing them by harmonic vibrations. If `rotation` is already an
  included sector, the pipeline does not add another rotational contribution.

For consecutive separable convolutions the common output is accepted directly:

```python
from matrix_rovib import convolve_discrete_levels
from matrix_thermo import thermo_pipeline

sam_lam = convolve_discrete_levels(
    sam_statistics, lam_excitation_levels_cm, lam_statistical_weights,
    sector='LAM', zero_point_cm=lam_zero_point_cm,
)
combined = convolve_discrete_levels(
    sam_lam, rotational_levels_cm, rotational_weights, sector='rotation',
)
result = thermo_pipeline(xyzin, statistical_states=combined)
```

The SAM model excludes the LAM coordinates already represented in the DVR.
LAM ZPE is supplied explicitly and added once. Repeated sector convolution is
rejected. Coupled LAM-rotation spectra come from LOCK's existing joint solver;
they must not be replaced by a separable LAM/rotation product without validation.
Statistical weights already contain the intended degeneracies; no extra symmetry
number is silently applied by the convolution. This interface does not itself
prove SAM/LAM separability, spectral completeness or a full SCTST continuation.

All existing entry points remain available. Base KINETICS imports keep advanced
TRINITY/DVR dependencies lazy. Regression checks cover the original tools,
shared-owner identity, last-level gap matching, higher occupation terms,
complete explicit shells, spectral equality, chained convolution and the
thermochemical prohibition on double rotational counting.
