# Planar-reference Ia review, 26 October 2026

## Status

This review has **not produced a qualified replacement SE fit**. The added
analytic field variants are experimental. Successful derivative and reference
closure checks do not establish that their off-axis electronic predictions
or their rotational corrections are sufficiently accurate for SE work.

All numerical work was performed on Mac Studio, whose identity was verified
as `Mac.homenet.telecomitalia.it`. Oracle was also checked as `oracle.sns.it`;
its previously completed basis jobs were inspected, not restarted. No new QM
points were acquired and the two original electronic holdouts were excluded
from all training sets.

## Confirmed results

- Both the original one-LAM and the coupled models use the same full-precision
  planar source. Its reference coordinates have zero out-of-plane components.
- The archived LOCK J0/J1 calculation was reproduced: parent water-DVR
  corrections are approximately (-30.769300, -24.132985, -4.694377) MHz.
- Replacing only the transverse ZPE in this one-dimensional control, after
  anchoring the archived Hessians, gives (-30.604417, -23.917243, -4.610554) MHz.
- The initial coupled mean path disagrees substantially with the already
  acquired relaxed-water geometries: B differs by about 36 MHz at 45 degrees
  and 107 MHz at 60 degrees. These are path-model discrepancies, not fitted
  experimental residuals.
- A mean-path construction using the measured mixed Hessians reproduces the
  archived transverse harmonic spectra to within about 0.053 cm^-1 when the
  measured Schur curvature is supplied. The measured-valley scalar reproduces
  the relative transverse ZPE within about 0.023 cm^-1 on the five old Hessian
  points. These are checks on that path, not independent four-dimensional
  electronic validation.
- The original reference response b1, b2 and Hbb first derivative already
  agree with the complete stationary F3 contraction (b2 discrepancy about
  2e-15). An allegedly missing reference transverse cubic term is therefore
  **not** a demonstrated cause and must not be patched into it again.

The coupled parent pilot with measured mixed jets and a measured-valley
scalar gives DeltaVib approximately (-88.515045, -153.670903, -73.010870) MHz.
It uses P4/q9/k5/w33/Q8 and is **not numerically or electronically qualified**.
Some field variants still have independent off-axis energy discrepancies of
order 10--30 cm^-1. No new isotopic production table or final SE covariance
has been derived from these pilots.

A subsequent saved-wavefunction support audit normalized the pilot ground
state to 0.9999999999999988. With explicitly reported angular neighbourhood
scales (0.35, 0.35, 0.35, 0.7) rad, the neighbourhood of the second electronic
holdout contains 31.0 percent of the probability. The neighbourhood radius
is a diagnostic convention, not an uncertainty bound. Its large electronic
discrepancy cannot be dismissed as an irrelevant far-tail observation.
The water-angle RMS is about 65.3 degrees, and 57.1 percent of this pilot's
probability lies beyond 60 degrees. No source observations were added.

`fit_frozen_field_scalar.py` provides a separate consistency experiment:
fit frozen electronic energies directly, then construct the relaxed scalar
with the same declared bath used in the Hamiltonian. The reconstructed
old-path observations and the final scalar therefore share exactly that
bath. This experiment is not an adopted production model.
Its frozen-energy holdout errors are approximately (28.52, 7.72) cm^-1;
the old-path Hessian discrepancies grow to about 2132 cm^-1, and its broad
angular grid contains an unwanted minimum near water angle 180 degrees.
It was therefore rejected before any nuclear production or isotope SE fit.
No claim is made that further electronic acquisitions are necessary: this
experiment demonstrates a deficient analytic representation, not a source
acquisition requirement.

## General code and reproducibility

`response_bath` can deserialize bounded sums and Hermite response fields and
returns the analytic second derivative of its relaxation energy. The latter
was checked against finite differences on the remote host. Its errors
decrease by approximately four on halving the differentiation step.

`periodic_valley` and `periodic_surface_correction` provide optional analytic
families. Their reference, parity and derivative checks are separate from
electronic model qualification. Existing scalar families remain selectable.

The isotope observable cache now reads the same declared bath-model path as
the nuclear solver. The nuclear driver supports explicitly recorded scalar-
only field replay; metric, mass and model provenance must match. Replay does
not authorize a change to the physical geometry or mass fields.

The campaign bundle must supply the archived full electronic field, native
source, original runtimes, old one-dimensional path and Hessians, original
LOCK driver/request, and `relaxed_hessian_source_metadata.json`. Start the
response reconstruction with `fit_relaxed_hermite_response.py`, which writes
`response_sources.npz`. Source transforms, mean-response variants, scalar
variants and LOCK reduction audits are kept as separate drivers so that an
unqualified model is not silently installed as a production replacement.

Local campaign artifacts are under
`morpheus_fam/complex/coupled_H_oop_DVR_20261025/relaxed_response_refinement`;
the remote campaign is
`/Users/vincenzobarone/morpheus_fam/Ia_coupled_H_oop_20261025/final_runtime_campaign`.
