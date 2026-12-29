# Retained-reference comparison

User request: compare the new augmented spectrum with def2-SVP and make the
comparison physically consistent. All execution uses the registered
`matrix trinity electronic-spectrum-compare` command and existing owners:

- `FullOpticalResponseModel.restore_checkpoint` verifies saved operator and
  array fingerprints; the exactly retained density-frame dipoles preserve the
  original gauge. Its laser reference is reproduced to 1.63e-13 relative error.
- `TDAPoleResponse.polarizability` evaluates the retarded SE and DFT poles,
  without SCF, new diagonalization or changed fitted parameters.
- SciPy trapezoidal integration and TRINITY's existing profile metrics compare
  the 201 shared saved nodes without interpolation or fitted shift/rescaling.

The comparison ran on the identity-verified Oracle compute host, with eight
threads. Its complete numerical output is in `comparison.json`.

The two spectral protocols have different occupied/virtual selection: the
published def2-SVP calibration reference has its original 80-eV gap window,
and the augmented result is untruncated. Both use full response and damping
0.0037 hartree. This comparison therefore cannot isolate a basis-only effect.
The separate archived laser and spatial SERS controls ARE untruncated for both
bases, and are used for conclusions about the basis dependence at 514.5 nm.

CA retains its fitted material relaxation and linewidths; no artificial common
width is substituted into that physical model. All four displayed spectra use
energy times Im(alpha) and no additional Gaussian convolution. These damped
profile norms are distinct from the manuscript's Gaussian calibration scores.

The primary maximum shifts from 3.750 to 3.650 eV. Frozen-model damped-profile
errors change from 0.333/0.393 (SE/CA) to 0.616/0.639. In the matched untruncated
SERS controls, fixed CA is 8.0% below augmented DFT for Ag and 10.0% below for
Au, while SE is 67.2% and 33.6% below. The Ag-over-Au ordering and closer CA
vertex enhancement persist; broad-spectrum quantitative agreement does not.

Manuscript Figure 6, its discussion, the SI comparison table and the conclusions
were aligned to these separate statements. No new electronic reference or fit
was introduced.
