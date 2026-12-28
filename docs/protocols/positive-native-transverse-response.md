# Five-Hessian positive native transverse response

Owner: ARCHITECT. Installed KEYMAKER protocol:
`zaff-positive-transverse-response.v1`.

## Input and source budget

Use the stationary minimum and TS fields, the already established IRC,
and **five off-TS Hessians**, fixed at −0.50, −0.15, −0.05, +0.15 and
+0.50 Å√amu. The source TS kernel is the sixth observation. The electronic
level and basis belong to the source calculation; this fit introduces no
restriction to FCI or any other electronic method.

Stationary derivative archives must retain their signed normal vectors,
ordering and degenerate-mode basis together with frequencies, masses and
the frozen coordinate definition. Frequencies alone cannot recover that
basis. Check the archive gauge before reuse; preserve rejected data.

Use one frozen, nonredundant SMITH internal definition with the lowest
symmetry along the channel. Transport the Cartesian gradients and Hessians
into the common TS oscillator-scaled native SAM section, including the
nonstationary gradient–geometry-curvature term. Reaction, rigid and LAM
coordinates remain fixed during SAM differentiation. Verify the geometric
LAM direction against the retained SAM space along the entire path; an
index-disjoint mode list alone does not establish physical separation.
Independent LAM
sectors keep their existing analytic-fit DVR spectra and provenance.

The positive response is `K0^(1/2) exp(sum A_j u^j) K0^(1/2)`, with five
powers of bounded inverse-fourth forming/breaking progress. Select the
largest fixed-grid ridge meeting the 10 cm⁻¹ kernel-element tolerance.
Do not use rates to select parameters and do not repair negative input
curvature. This stage estimates a quadratic response, not all unobserved
purely transverse cubic and quartic derivatives.

## Executable KEYMAKER request

Run on the declared, verified Oracle or Mac Studio host:

```sh
matrix-keymaker --zaff-positive-transverse request.json
```

The request has these exact keys (SHA256 values must be computed from the
actual input files):

```json
{
  "schema": "matrix.architect.positive_transverse_request.v1",
  "compute_host": "Mac.homenet.telecomitalia.it",
  "observations": {"path": "native_kernel_observations.npz", "sha256": "EXACT_SHA256"},
  "coordinate_definition": {"path": "TS.xyzin", "sha256": "EXACT_SHA256"},
  "breaking_bond": [1, 2],
  "forming_bond": [2, 5],
  "output_directory": "positive_response",
  "kernel_coordinate_convention": "common_TS_oscillator_scaled_native_SAM"
}
```

Atom pairs are **zero based**, illustrative only, and must match the source
atom mapping. The archive has exactly `positions`, `geometries`, `kernels`,
`masses`, `symbols`, `sam_modes`, `lam_modes`. Geometry units are Å;
`kernels` are hartree per product of TS oscillator coordinates. Modes
are indexed in the full non-linear TS normal basis: reaction 0, with the
remaining indices partitioned disjointly between SAM and LAM.

Output: `positive_native_response.npz` and `result.json`, bound to input
and output SHA256 values. A successful exit qualifies **only the kernel
fit**. It explicitly leaves the scalar-potential and molecular-rate flags
false. The scalar and kinetic owners consume the fit and perform the
following promotion checks.

## Scalar and complete-rate qualification

1. Embed the response with the shared protected scalar IRC refinement.
   Preserve source IRC energies/gradients, acquired Hessians, TS four-jet,
   endpoint fields and dissociation support.
2. Check full Cartesian scalar derivatives and rigid covariance. Recompute
   the resident cubic/quartic fields and HDCPT2 spectra with metric terms.
   Retain every original qualified kinetic node; no sign clipping or
   discarding an additional problematic node.
3. Use shared regularized Wang–Landau occupation statistics and disjoint
   high-occupation completion, followed by SAM–LAM–rotation convolution.
   Keep TS transmission and reactant denominators identical in paired
   comparisons. Do not add an empirical kinetic multiplier.
4. Halve resident finite-difference steps and require complete rate changes
   below 1%. No source observations are added for this convergence check.
5. When an analytical PES exists, compare with the **same complete kinetic
   calculation** on that PES. The practical reconstruction criterion is
   30% over the prescribed temperature range, separate from experimental
   accuracy and from numerical convergence. Report the actual error.

Qualified OH + CH₄ and H + NH₃ examples, complete rates and scalar controls:
[report](../reports/native_positive_transverse_response_20261026/README.md).
The unchanged transfer to H + C₂H₆ is an additional molecular test.
