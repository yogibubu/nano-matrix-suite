# Ag20 retained-reference comparison

Registered nano-MATRIX tool: `matrix trinity electronic-spectrum-compare`.
The full-response def2 checkpoint is restored with its exact retained orbital-
gauge dipoles and checksum-validated matrices. No SCF, eigensolve, fitted shift,
rescaling, interpolation or extra Gaussian convolution is performed.

`common-damped-spectra.npz` contains the 201 common energy nodes and complex
alpha for def2-SVP, aug-cc-pVDZ-PP, CA and SE. The quantum damping is 0.0037
hartree; CA retains its original fitted material damping. `comparison.json`
contains peak positions/heights, integrated profiles, frozen-model errors,
and the separately matched untruncated laser/SERS basis controls.

The spectral def2 reference retains the published 80-eV orbital-gap window;
the new aug spectrum is untruncated. This is a comparison of the two reference
protocols, not an isolated basis-only test. Both bases are untruncated in the
separate saved laser/SERS controls. Gaussian calibration scores in the paper
are not replaced by the damped-profile scores computed here.
