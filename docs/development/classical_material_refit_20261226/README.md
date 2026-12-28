# Classical metal-response calibration controls

All response calculations ran on the verified Linux compute host, using saved
DFT poles, Raman tensors, geometries and atomic quadrupole susceptibilities.
No SCF calculation or electronic parameter changed. Published material defaults
in the scientific package remain unchanged; fitted material dictionaries are
explicit inputs.

The existing quadrupolar atomistic response and SERS contraction are reused.
Direct and iterative local fields agree within 2e-11 for the selected Ag/Au
profiles. The Ag dipole-width control independently reproduces those fields
within 4e-12 and checks the neutral static Gaussian energy/response system.

## Selected results

Ag retains its original relaxation time and effective transfer area. Their
joint fit improves the band-1 enhancement only from 5.873 to 5.891 and is not
adopted. The authorized dipole-width scan covers 25 factors from 0.70 to 1.30.
Only the original width meets the combined non-deterioration constraints:
static polarizability, two full-spectrum errors, separate real/imaginary
polarizability at 514.5 nm, total strength, static stability and optical
passivity controls. This is a finite scan, not a proof over all widths.

Au uses the accepted bounded-fit optical variant: tau = 1272.072 atomic units
(30.77 fs), area = 5.46714 bohr^2. The band-1 enhancement is 14.180 versus 9.768
with the original coefficients and 14.522 for the DFT local-field reference.
Global spectral error, real polarizability error and total strength error
improve; the imaginary polarizability error is unchanged to roundoff.
The normalized band ratios and regional spectral strengths do not improve
uniformly. The constraints must not be described as uniform spectral accuracy.

Extending Au's relaxation-time bound from 4 to 16 times the original yields an
enhancement of 14.416, with tau again at the bound. This is a sensitivity test;
the four-times bounded profile remains the selected variant. The lifetime is
not independently determined by this calibration.

## Qualifications

Original Ag's laser/Stokes response is passive, while a portion of the 1–6 eV
scan has negative absorptive response. The same issue is present without
quadrupoles and originates in the chosen published-parameter/Johnson–Christy
tabulated-permittivity decomposition. Negative values are retained. The width
scan requires no worsening of this minimum and separately checks positive
laser/Stokes response; it does not certify full-band passivity of original Ag.

The Ag experiment supplies three digitized relative-area ratios, not absolute
enhancements. No Au experimental area reference is included. Experimental
ratios are reported independently and are not targets in this DFT-based fit.

## Reproduction

Run `tools/benchmarks/refit_classical_sers_tau_area.py` with the saved response
root, publication reference, experimental record and output directory, then
`report_classical_sers_tau_area.py` for the Ag-original/Au-refitted comparison.
Run `probe_classical_sers_dipole_width.py` with the same response and publication
roots to reproduce the Ag width scan. All tools enforce the compute-host
identity. Full records and figures are retained in the SERS paper data directory
`classical_material_refit_20261226`.
