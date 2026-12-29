# Untruncated def2-SVP counterpart of the augmented spectrum

Explicit user request: remove the def2-SVP orbital-gap cutoff as well, run
through TRINITY from retained orbitals without SCF, and replace the spectral
comparison only after qualification.

Existing scientific owners reused: `reference_state.retain_response_orbitals`
restores the original legacy frame, `response_checkpoint.ResponseActionArchive`
retains native products, `cached_full_response_action` supplies the exact
complete X/Y action, and `RecycledShiftedResponse` supplies the same numerical
solver used for the augmented spectrum. The registry/CLI already provides
`matrix trinity electronic-spectrum`; no independent driver was created.

The saved frame contains 190 occupied and 430 virtual orbitals. Its complete
dipole symmetry sector has 40,852 X/Y amplitudes. Both fitted-integral files
and five complete-space laser/Stokes solutions are retained unchanged. The
loader supports legacy data only through the existing reference-state owner.
Each initial solution is checksum-bound, its exact orbital frame must match,
and a NEW ORIGINAL native product qualifies its original-equation residual.
No product is invented from the approximation A*x = b + z*x.

The matched request uses CAM-B3LYP, def2-SVP and its associated 28-electron Ag
ECP, def2-universal-jkfit, unpruned (99,590) atomic quadrature, damping 0.0037
hartree and the same 202 frequencies as aug: 201 nodes on 1--6 eV plus exact
514.5 nm. All occupied/virtual transitions are retained. The saved untruncated
laser target is 1336.0635666467924 + 294.45987484035714i bohr^3. The same 1e-5
working / 1e-6 verification thresholds, independent native controls and optical
stability gates are retained. A finite 600-product budget bounds the run.

Qualification before launch: 17 initialization/reference/full-action tests and
7 compiled-exchange tests pass on Oracle. The optional existing parallel DF
extension was built in the isolated runtime, without changing its source or
the default installed release. The native action is additionally compared at
the production dimension before the accelerated solver is accepted.

The current 80-eV def2 comparison remains the OLD protocol comparison. It must
not be relabeled as untruncated or used as a substitute for this computation.
After the new result qualifies, `electronic-spectrum-compare` will compare
the two untruncated saved spectra on their common nodes, with no interpolation
or refitting, and the manuscript, SI, figure and data will be updated.

## Completed full-space result

The run has completed and passed all gates: maximum full-space residual
6.66412845e-7, and all four independent native controls below 1e-6. Working
and verification spectra differ by at most 9.98190438e-8 in relative complex
alpha and 1.24775152e-8 in the absolute absorption-profile norm, with unchanged
resolved grid maxima. The pre-validation report counts 212 products; the
durable archive contains 216 after the four final original-kernel controls.
All preceding products/checkpoints are retained, with no new SCF.

The registered comparison tool now uses complete spaces for both DFT spectra.
The def2 principal maximum is 3.725 eV, height 19745.40705 and common-grid
integrated profile 12452.97503; aug gives 3.650 eV, 16668.92643 and
11941.19785. Frozen SE/CA profile errors are 0.33961448/0.39616098 against
def2 and 0.61571368/0.63903558 against aug. The basis comparison therefore
retains the reported conclusions without a mismatched orbital-gap cutoff.

The Desktop manuscript, SI, Figure 6, SI Table S4, qualified supporting data
and PDF files have been updated and their changed pages visually verified.
Other primary calibration/windowed-field controls are explicitly identified
and unchanged. Both final TeX logs have no overfull or undefined-reference
warnings. The large-particle figure remains before Conclusions.
