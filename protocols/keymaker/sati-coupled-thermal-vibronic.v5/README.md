# SATI: optional signed final curvatures in local thermal absorption

The full initial Gibbs-trace owner accepts an explicit policy in request schema
`matrix.trinity.coupled_thermal_request.v5`:

```json
{
  "schema": "matrix.trinity.coupled_thermal_request.v5",
  "final_curvature_policy": "retain_in_local_response"
}
```

These are the two additional/versioned fields of a complete v4-style request,
not a standalone numerical input. All initial/final fields, optical operators,
source fingerprints, qualification records and numerical controls are required.
Select `require_positive` to retain the conservative final-curvature check.
Existing v4 requests retain that check automatically.

Run through KeyMaker with `--coupled-thermal-vibronic request.json
--coupled-thermal-output result.json`. The registered owner is
`matrix_trinity.correlated_thermal_workflow.run_correlated_thermal_workflow`;
the retained namespace contains SATI's coupled vibronic extension.
The low-level assembler exposes the Boolean keyword
`allow_local_unstable_final=True`, defaulting to `False`.

The opt-in preserves signed final potential curvatures exactly. It changes no
frequency, coupling, coordinate partition, kinetic metric or tolerance. Positive
initial harmonic frequencies, a positive final kinetic metric and Hermitian
operators remain required. Only S0 defines the thermal preparation. A Gibbs
state of an inverted final potential is neither constructed nor assumed.

The result records the chosen policy and the minimum final SAM curvature for
each electronic state. Convergence of the broadened absorption profile and
initial Gibbs normalization must still pass under basis refinement, alongside
quadrature and independent DVR basis/domain checks. Merely assembling a finite
Hermitian matrix does not qualify a spectrum or assert a globally bound
excited-state potential. A failed refinement remains visible in the result.

## Compiled execution and restart

SATI keeps the active-by-bath arrays contiguous throughout the tensor sum.
Compiled double-precision CSR kernels parallelize independent output rows.
Only products containing an exactly zero finite-basis factor are omitted;
all physical fields and every nonzero coefficient remain unchanged. The basis,
thermal purification, broadening and acceptance thresholds retain their input
values. No additional electronic calculation is involved.

The standard owner accepts `checkpoint_directory` and `status_callback` keyword
arguments. Each completed basis budget has an atomic profile and a record bound
to the complete request SHA-256 and profile SHA-256. A restart verifies these
records and reuses completed budgets before advancing. Numerical convergence
remains a separate requirement; reusing a checkpoint does not certify a spectrum.

Intermediate propagation is protected as well: the purified initial packet,
each completed optical channel and the current three-vector Lanczos recurrence
are stored separately. Restarts restore the recurrence coefficients, spectral
checks and remaining iteration budget. A changed operator/input identity or a
corrupt artifact is rejected. Exactly empty rows of an individual sparse bath
factor are bypassed only for that product; the full common coefficient basis
remains unchanged.

KeyMaker exposes this restart facility directly:

```sh
python -m matrix_gui.keymaker_cli --coupled-thermal-vibronic request.json \
  --coupled-thermal-output result.json --coupled-thermal-checkpoints run/checkpoints
```

Gaussian profile reconstruction also uses a compiled grid kernel. It omits
only contributions whose unscaled exponential is exactly zero in binary64;
subnormal tails are retained. The physical Gaussian width is unchanged.
