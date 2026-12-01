# Two electronic states: native ESALC/GF harmonic FC and HT spectra

## Ownership and scope

The native harmonic fields belong to **TRINITY**, the nonredundant internal
coordinates to **SMITH/ESALC**, and the normal-mode solution to **Wilson GF**.
Both states use the same frozen internal-coordinate chart. No imported
Cartesian normal-mode overlap is substituted for the ESALC model. LOCK exposes
the same implementation through its public API and command line.

The present service computes electric-dipole **one-photon absorption and
emission** for two local quadratic electronic potentials, with **FC**, **HT**,
or **FCHT** transition properties, Duschinsky mixing and finite temperature.
It includes the signed FC–HT interference; a forbidden Condon transition is
not discarded if HT makes it active.

L718 in the user's local GDV installation and its keyword guide were inspected
for conventions, FC/HT separation, temperature, TI/TD organization and
real-time determinant phases. The public methodological references are:

- A. Baiardi, J. Bloino and V. Barone, *J. Chem. Theory Comput.* **9**,
  4097–4115 (2013), [doi:10.1021/ct400450k](https://doi.org/10.1021/ct400450k).
- J. Cerezo and F. Santoro, **FCclasses3**, *J. Comput. Chem.* **44**,
  626–643 (2023), [doi:10.1002/jcc.27027](https://onlinelibrary.wiley.com/doi/10.1002/jcc.27027).

FCclasses3 motivates class-limited progression selection and analytical total
strength checks. This implementation uses native MATRIX fields and independent
Gaussian recurrences/contractions. GDV and FCclasses source is not packaged
or required at runtime. It is not a declaration of complete numerical or
functional equivalence with either program.

## Prepare the shared internal-coordinate model

The preferred Python route consumes fields already built by TRINITY in a
common SMITH chart:

```python
from matrix_trinity import ESALCHarmonicState, harmonic_vibronic_from_esalc

initial = ESALCHarmonicState.from_trinity(
    initial_field, reference_esalc=s_initial,
    coordinate_identity=common_chart_identity, label="S0",
)
final = ESALCHarmonicState.from_trinity(
    final_field, reference_esalc=s_final,
    coordinate_identity=common_chart_identity, label="S1",
)
model = harmonic_vibronic_from_esalc(
    initial, final, electronic_gap_cm=gap_at_expansion_points_cm,
    transition_dipole_au=electronic_transition_dipole,
    transition_gradient_esalc_au=electronic_transition_dipole_derivative,
)
```

The state adapter accepts a native TRINITY field or an acquired-field wrapper.
Its harmonic force matrix is in hartree per internal-coordinate product, and
its contravariant Wilson metric in inverse amu with the corresponding chart
units. External rotations/translations must already have been removed by the
native coordinate producer. Nonredundant positive metrics and positive harmonic
frequencies are checked. Chart identities must agree: independent ESALC bases
must first be transported using the existing native common-gauge machinery.
Identity labels do not replace that physical transport.

All state centers/reference points are actual values in the same chart, not
unmatched displacement vectors in independently regenerated normal modes.
The transition dipole and its gradient must also use a common body frame and
a coherent electronic phase. They are **electronic transition** properties;
permanent-dipole derivatives from an ordinary vibrational IR calculation are
not interchangeable with them.

At each state the existing GF solver diagonalizes
`G^(1/2) F G^(1/2)`. Its canonical coordinate matrix is
`T = G^(1/2) U * HESSIAN_EIGENVALUE_TO_CM / sqrt(CM_PER_HARTREE)`.
The normal-coordinate relation is obtained as
`Q_final = solve(T_final, T_initial) Q_initial + solve(T_final, s_initial-s_final)`.
Both local Wilson metrics and the full coordinate Jacobian are retained.
A nonorthogonal map is not replaced by an orthogonal polar fit; its determinant
also enters wavefunction normalization. Arbitrary invertible redefinitions of
the common internal coordinates leave the calculated correlation invariant.

Optional native `gradient_hartree` supplies a quadratic expansion away from a
minimum. The service finds its harmonic minimum by `s_min=s_ref-F^-1 gradient`
and applies the energy relaxation correction. Thus the same producer accepts
adiabatic minima or stable vertical quadratic expansions. Shift/gradient
approximations can reuse a reference field explicitly. This does not support
an unstable final Hessian by deleting imaginary modes. Transition properties
refer to `transition_reference_esalc` (default: the initial expansion point);
the linear property is transported to the relaxed initial minimum.

The kernel uses a linear transition dipole in the initial dimensionless normal
coordinates. The native producer transforms the ESALC derivative to this
convention. Reversing the model for emission transforms coordinates, shift,
transition dipole and derivative together, including complex conjugation.
The electronic gap refers to the final-minus-initial electronic energy at the
supplied expansion points; ZPE and any quadratic relaxation are applied once.

## Conventions for comparison with L718

- The native property expansion is expressed in the initial dimensionless
  normal coordinates. L718 supports alternative property-reference conventions;
  its `TransposedHT` option describes the initial-state expansion for absorption.
  Transform the same physical transition property before comparing results.
- L718's Gaussian HWHM converts to the native Gaussian standard deviation by
  `sigma = HWHM / sqrt(2*log(2))`. Lorentz widths here are already HWHM.
- Compare overlaps and unweighted transition-dipole strengths before comparing
  optical spectra with frequency prefactors or a wavelength-axis Jacobian.
- Set the same physical electronic/ZPE origin, temperature, progression limits
  and time-grid/broadening controls. Matching a default keyword name alone does
  not establish an equivalent calculation.

## Independent TI and TD calculations

```python
from matrix_trinity import harmonic_vibronic_ti, harmonic_vibronic_td

ti = harmonic_vibronic_ti(model, temperature_K=300,
    maximum_initial_quanta=3, maximum_final_quanta=10, maximum_class=2)
td = harmonic_vibronic_td(model, temperature_K=300,
    time_step_fs=0.5, time_points=1025, gaussian_sigma_cm=100)
```

**TI** uses normalized multivariate Hermite recurrences generated by the exact
Gaussian overlap. A linear coordinate insertion supplies HT amplitudes using
the same cached integrals. `maximum_class` limits simultaneously excited modes;
quanta, state, transition and integral-cache limits are explicit. The class
limit applies separately to each state. The report
contains retained thermal population, FC/HT/interference contributions,
computed and reported strengths, and the fraction of the analytical total.
Truncation and an intensity-output floor never trigger renormalization.
Too small a ground-state seed causes an explicit TI underflow error directing
the user to TD; low coverage is not labeled converged.

**TD** evaluates the harmonic thermal trace by an analytic Gaussian contraction,
independent of all TI cutoffs. It does not Fourier-transform a truncated stick
list or propagate a finite Fock matrix. The calculation uses compiled NumPy
linear algebra and bounded time chunks. A logarithmic determinant on the
analytic unit-disk branch avoids the sign jumps of a wrapped determinant square
root and the caustics of real-time coordinate Mehler kernels. A zero-time
check enforces the exact thermal sum rule for the selected transition property.

The Fourier transform removes the known 0–0 carrier before sampling and restores
it on the spectral axis. Returned correlations include that carrier. Gaussian
standard deviation `gaussian_sigma_cm` and Lorentz HWHM `lorentz_hwhm_cm` are
applied as time-domain dephasing. The output gives the frequency step, relative
Nyquist range, endpoint-tail diagnostic, integrated strength and negative-density
area; it never silently clips negative values. Tail convergence alone does not
establish time-step/aliasing convergence. Compare a smaller time step and a
longer time window when qualifying a physical spectrum.

The complete thermal dipole-strength sum rule is
`|mu0|^2 + sum_a |dmu/dx_a|^2 * coth(hc*w_a/(2*kT))/2`.
The integrated FC–HT interference is zero in the centered initial harmonic
ensemble, although its frequency-resolved contribution generally is not zero.
The reported line strengths and density are raw dipole strengths in atomic
units, not absolute absorption cross sections or Einstein coefficients.
Photon-frequency prefactors, rotational contours, solvent ensembles, anharmonic
LAM, nonadiabatic transitions and additional spectroscopies are outside this
first harmonic electric-dipole service.

## Reproducible command-line workflow

```sh
matrix trinity vibronic examples/trinity/esalc_vibronic/request.json \
  --out build/esalc_vibronic.json
# Identical owner and numerical implementation:
matrix lock vibronic examples/trinity/esalc_vibronic/request.json \
  --out build/esalc_vibronic_lock.json
```

The request schema is
`docs/schemas/matrix.trinity.esalc_vibronic_request.v1.json`.
Its `initial` and `final` records contain native F, G, ESALC reference values,
optional gradients and one common coordinate identity. Global `temperature_K`,
`kind` and `operator` apply to both optional `ti` and `td` blocks. Complex
transition properties use `{ "real": [...], "imag": [...] }`.
Unknown controls are rejected. Exit status 2 and `incomplete_numerical_controls`
identify failed requested coverage/window/internal consistency controls; the
result and its diagnostics are still written. Passing these internal checks
is not a declaration of experimental accuracy or complete grid convergence.

```sh
python examples/trinity/esalc_vibronic/run.py \
  --out build/esalc_vibronic --plot
```

The example uses **illustrative two-dimensional ESALC harmonic fields**, not
excited-state data for a claimed experimental molecule. It produces 660 TI
lines, preserves distinct initial/final Wilson metrics, and compares TI and TD
on the same Gaussian-broadened grid. Its native coordinate map is measurably
nonorthogonal, so the test would not be equivalent to silently aligning two
Cartesian mode matrices. Results and comparisons include explicit model scope.

## Explicit harmonic PES models

Set `pes_model` at request level (also a keyword of
`harmonic_vibronic_from_esalc`):

| Model | Expansion data for the other state | Approximation |
|---|---|---|
| AH | its minimum, Hessian and local Wilson metric | two adiabatic harmonic surfaces |
| AS | its minimum and electronic energy | reference Hessian and metric |
| ASF | its minimum and Hessian | final curvature diagonal in reference normal coordinates |
| VH | gradient and Hessian at the reference minimum | quadratic vertical relaxation |
| VG | gradient at the reference minimum | reference Hessian and metric |
| VGF | gradient and Hessian at the reference minimum | diagonal updated curvature and vertical relaxation |
| gVH / local | both local quadratic fields, possibly nonstationary | explicit quadratic relaxation of both fields |

`local` preserves the original general-field behavior. `reference_state` is
`initial` by default; set it to `final` to expand a vertical emission model at
the emitting upper-state minimum. Initial/final still identify the supplied
surfaces; `kind=emission` reverses the spectroscopic orientation. The electronic
gap always means final minus initial energy **at their supplied expansion
points**, before harmonic relaxation and zero-point correction. AS/VG do not
require a Hessian or metric for the nonreference surface. The simplified
models freeze its metric to the reference metric. ASF/VGF resolve arbitrary
mode gauges inside exactly degenerate reference-frequency subspaces by
diagonalizing the projected other-state curvature in each such subspace.

Explicit A models reject nonstationary minima; V models require an explicit
gradient and a common reference point. Instabilities are rejected, never
removed silently. A nonstationary ESALC Hessian must contain the gradient-times-
coordinate-curvature term. Use the existing SMITH `curvilinear_hessian` when
transporting Cartesian derivatives; a simple linear Hessian projection is
insufficient away from a stationary point.

## Compiled and parallel execution

Both TI and TD accept `workers` (0 = at most four available CPUs, 1 = serial).
TI counts the full class/quanta space analytically before allocation. Compiled
combinatorial unranking fills independent occupation rows. A single topological
integral cache is shared by compiled GIL-free transition kernels. There is no
per-worker recurrence-cache duplication, empirical intensity prescreening or
molecule-specific branch. Integral values are evaluated in topological order;
selection and transition rows are distributed across workers. Energy ordering
is stable and budgets select the same transition prefix at every worker count.

TD evaluates independent time chunks with a bounded number of live tasks and
one BLAS thread per worker. The declared matrix workspace budget bounds the
**sum** of simultaneous chunks, not a separate budget for every worker; output
arrays and FFT storage are additional. HT contractions need four linear-solve
right-hand sides instead of `2N+1`. Exactly unoccupied thermal variables are
removed algebraically; at zero temperature this halves the Gaussian dimension.
Finite nonzero thermal factors are retained without a cutoff.

TD also accepts `fft_workers` (0 = at most three CPUs). SciPy PocketFFT performs
a batched Hermitian FFT on FC, HT and interference correlations. Three
independent real transforms permit actual FFT-level parallelism. This is not a
claim that one isolated 1D transform scales across all CPUs. The returned
`component_densities_au2_per_cm` retain signed interference and sum to FCHT.
FFT endpoint handling, area and frequency signs are tested against the full
complex inverse transform. First-call Numba compilation/loading is separate
from steady-state timings. Parallel overhead can outweigh gains for small
models; use the reported execution controls and short representative timings.

The qualification and archived Python baseline are in
`docs/reports/trinity_vibronic_harmonic_optimization_20261020/`. The speedups
there are against the previous implementation, not measured speedups over
Gaussian l718 or FCclasses. Anharmonic SAM/LAM spectra are outside this harmonic
increment; changing harmonic frequencies alone does not produce anharmonic
transition amplitudes.

## Name

**SATI** means **Symmetry-Adapted Transition Intensities**. Its spectral CLI is
`matrix sati vibronic request.json --out result.json`; the TRINITY and LOCK
frontends reuse the same native implementation.

## Harmonic photophysical building blocks

The library exports `harmonic_radiative_emission_rate`,
`harmonic_nonradiative_rate`, and `spin_orbit_mixed_electronic_states` through
TRINITY and LOCK. Radiative emission sums vacuum Einstein A coefficients from
positive-energy, unbroadened TI lines. Its completeness diagnostic is a dipole
sum rule; convergence of the photon-energy-cubed moment still needs a larger
progression. No spin degeneracy factor is inserted implicitly.

Nonradiative calls require three complex coupling channels **in Hartree**, with
optional `(3,N)` coefficients multiplying dimensionless initial-mode positions
and momenta `p=-i d/dx`. These are coupling operators, not transition dipoles.
The Gaussian engine includes the position/momentum commutator. Supplied channel
weights are nonnegative and are not normalized. Choose `method='TI'` for a direct
Voigt energy-conservation sum or `method='TD'` for the Fourier density at zero
energy. A nonzero linewidth is required and remains a physical/model input.
Time-step, window, interpolation and linewidth sensitivity are separate rate
convergence questions. An incomplete NAC vector is not automatically promoted
to a complete nonadiabatic operator; metric/divergence/scalar terms must be
consistent with the supplied coupling model.

The electronic SOC helper diagonalizes `diag(E)+H_SOC` and transforms all three
Hermitian dipole matrices coherently. Triplet sublevels and emitting populations
are explicit. Its reference dipoles can feed a phosphorescence model, but the
helper does not compute nuclear derivatives of SOC mixing eigenvectors or obtain
SOC/NAC data from a QC backend. Full spin-vibronic HT requires those extra data.
The targeted qualification uses analytic oscillator limits and an electronic
mixing model, not a molecular phosphorescence or internal-conversion benchmark.
