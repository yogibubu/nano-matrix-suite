# SATI harmonic resonance Raman

SATI (Symmetry-Adapted Transition Intensities) computes coherent
Kramers–Heisenberg–Dirac electric-dipole Raman tensors from the same native
SMITH/ESALC and Wilson-GF two-surface harmonic models as its FC/HT spectra.
Both incident and outgoing dipoles retain complex phases. Multiple intermediate
electronic surfaces add **amplitudes before squaring**, not separate spectra.

## Use

```sh
matrix sati raman examples/trinity/resonance_raman/request.json --out build/raman.json
```

The request schema is `matrix.sati.resonance_raman_request.v1`, documented in
`docs/schemas/matrix.sati.resonance_raman_request.v1.json`. It contains:

- a shared `initial` lower-surface native ESALC state;
- `surfaces`: excited-surface states, electronic gaps, transition dipoles and
  optional ESALC transition-dipole gradients; each may select AH/AS/ASF/VH/VG/VGF;
- incident `laser_wavenumbers_cm` and `raman` solver controls.

`examples/trinity/resonance_raman/run.py` is an equivalent Python entry point.
The public library functions are `harmonic_resonance_raman` and
`run_esalc_resonance_raman_workflow`, exposed by both TRINITY and LOCK.

```python
from matrix_trinity import harmonic_resonance_raman
rr = harmonic_resonance_raman(
    model, [20000., 20500., 21000.], method="TD", operator="FCHT",
    gamma_cm=180., maximum_final_quanta=2, maximum_class=2,
    time_step_fs=.25, time_points=4097, workers=4,
)
```

Models must share the same lower-state normal basis, including phase and
ordering. The native ESALC producer now supplies `initial_normal_basis_sha256`
for this purpose. Multi-surface calls reject missing or mismatched identities.
No automatic alignment from frequency coincidence is attempted. A single
explicit `HarmonicVibronicModel` remains supported without a producer identity.

## Physics and output

For initial and final lower-state vibrations i and f, the tensor order is
(scattered Cartesian component a, incident Cartesian component b):

```
alpha_ab = sum_e,m [
  conj(D[f,m,a])*D[i,m,b] / (Delta[e,m]-E[i]-nu_L-i*Gamma[e])
 +conj(D[f,m,b])*D[i,m,a] / (Delta[e,m]+nu_L-E[f]+i*Gamma[e])
]
```

Denominators in cm^-1 are converted to Hartree before reporting polarizability
in atomic units. `include_antiresonant=True` retains the second term by default;
setting it false explicitly requests the resonant-only approximation.
`operator` selects FC, HT, or FCHT at **both** optical vertices. Products include
FC–HT interference and two linear HT insertions. Nonradiative nuclear-momentum
couplings are rejected for these electric-dipole Raman models.

`gamma_cm` is a positive **amplitude-denominator HWHM**, and may differ among
electronic surfaces. It describes intermediate-state lifetime/dephasing; it is
not the linewidth used later to draw a Raman band. Electronic surfaces do not
interact dynamically in this implementation.

Results contain complex `polarizability_au`, signed Raman shifts, external
quantum labels, incident/scattered frequencies and thermal populations. Positive
shifts are Stokes; negative shifts are anti-Stokes. Rayleigh is opt-in through
`include_rayleigh`. Populations are never renormalized after truncation.
Channels with nonpositive scattered photon frequency have zero physical cross
section and are counted explicitly.

The returned differential cross sections are in m²/sr for isotropic molecular
orientations, 90-degree detection and linearly polarized incident light,
resolved into parallel and perpendicular analyzed components. The complex,
possibly nonsymmetric tensor is averaged without dropping its antisymmetric
part. The vacuum prefactor is
`omega_L*omega_s**3*alpha_atomic_unit**2/(16*pi**2*epsilon_0**2*c**4)`.
This is the photon-count convention; multiplying by `nu_s/nu_L` gives the
scattered-power convention. No refractive-index/local-field model is inferred.
The output gives integrated stick cross sections. A plotting linewidth is a
separate postprocessing choice and must not be substituted for `gamma_cm`.

## TI and TD are independent intermediate-state treatments

**TI:** compiled native state selection and shared Hermite overlap recurrences
supply complex dipole amplitudes, not only one-photon intensities. Independent
external transitions run concurrently. Laser blocks bound denominator storage.
Class/quanta and dipole-pair budgets are explicit. For each Raman transition,
a Cauchy bound from missing dipole sum-rule strength bounds the omitted tensor
Frobenius norm by `C_H*sqrt(missing_S_i*missing_S_f)/Gamma`, doubled when both KHD
terms are included, and summed over supplied surfaces. It does not bound
missing electronic states or missing external Raman channels.

**TD:** a two-sided Gaussian propagator contracts the **infinite** excited
harmonic manifold analytically. Only the requested initial/final lower-surface
number states are enumerated. FC and two-vertex HT insertions are retained.
A separate compiled complex Hermite graph contracts external occupations.
This is not an FFT of the absorption autocorrelation and is not a finite
intermediate-state sum disguised as a TD calculation.

Time blocks are parallel with single-thread BLAS and a shared estimated
workspace budget. Integration uses cubic Lagrange interpolation of the
correlation and analytic exponential-carrier moments. Constant and polynomial
limits, including endpoint stencils, are independently checked. The lifetime
window yields an absolute omitted-tail tensor bound; it does **not** certify
the time step. Halve `time_step_fs` at fixed physical window to assess quadrature
convergence. `time_grid_converged=None` deliberately does not invent an automatic
convergence claim. Workspace diagnostics are estimates for numerical buffers,
not a guarantee on Python allocator or process RSS.

A successful CLI exit reports that the specified model was evaluated. The
result status `evaluated_with_explicit_convergence_controls` does not certify
complete molecular, electronic-manifold, external-state or time-grid convergence.

## Qualification and references

Checks cover an analytic elastic KHD tensor with both time orderings, Gaussian
propagators versus explicit FC/HT intermediate sums, complex phase covariance,
coordinate covariance, electronic-state interference, thermal Stokes/anti-Stokes,
TI/TD convergence, parallel reproducibility, and explicit memory/budget failures.
The example is synthetic, not an experimental molecular Raman benchmark.

Primary methodological references:

- Egidi, Bloino, Cappelli and Barone, *JCTC* (2014),
  [TI resonance Raman](https://doi.org/10.1021/ct400932e).
- Baiardi, Bloino and Barone, *JCP* **141**, 114108 (2014),
  [TD resonance Raman](https://doi.org/10.1063/1.4895534).

No Gaussian proprietary source is included. Anharmonic Raman, Raman optical
activity, explicit environmental dynamics and performance equivalence to l718
or FCclasses3 are outside this harmonic increment.
