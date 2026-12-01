Incomplete QM scan: Fourier reconstruction, 17 October 2026

Final scan: 64 normally converged constrained optimizations and 17 failures.
44 converged points retain all 218 nominal electronic basis functions. These
are the common input set for the energy and Cartesian geometry Fourier fits.
20 other converged points use only 217 functions (NBsUse); their observations
are retained in source_records.json and are not energy-shifted or refitted.
The last active job at snapshot time subsequently failed; see final_scan_status.json.

No failed QM energy or geometry enters the fits. No experimental frequency,
barrier scaling, molecular symmetry projection or geometric idealization is
used. Mass centering and proper scaffold alignment define the Cartesian frame.
Sine, cosine and mixed Fourier terms are selected with a finite-sample
complexity penalty. Nested leave-one-out repeats the entire harmonic selection.

Reproduction from repository root (choose an output directory that does not exist):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/validation/interpolate_lock_qm_scan.py examples/lock/dmtp_pi_qm/scan9 NEW_OUTPUT --qualify

Artifacts:
- report.json: provenance, electronic basis audit, model selection, nested
  validation, metric and native-solver diagnostics.
- producer.py: exact producer source snapshot; run the repository copy above
  so that its package-source bootstrap resolves the correct checkout.
- source_records.json: immutable raw point-record snapshot, including exclusions.
- fourier_coefficients.json: real multidimensional Fourier coefficients.
- surface.csv: original completed energies and reconstructed values, separated.
- reconstruction.npz: original/aligned observed geometry, fitted geometry and
  potential, and the mask specifying the actual fitting samples.
- outer_fold_predictions.npz: predictions after each complete observation is
  removed and the harmonics are reselected.
- lock_surface.npz: native LOCK surface on the original 9x9 diagnostic grid.
- lock_surface_grid39.npz: the same fitted functions sampled on a 39x39 DVR grid;
  this does not represent additional electronic-structure information.

Quantitative limits:
Energy training RMS is 2.3963e-5 cm^-1. Nested prediction RMS is 1.0844 cm^-1,
maximum 7.1933 cm^-1. A sparsely represented configuration makes the deletion
problem unidentifiable for some harmonics; the small training residual must
not be reported as predictive accuracy. Geometry nested RMS is 3.0798e-4 A
(mass-weighted atom RMS). Deletion sensitivities are not confidence intervals.

Native LOCK diagnostics use the geometric potential and compare the first nine
relative energies for J=0 and J=1, without experimental state assignments.
Grid 33->39 changes them by at most 0.045472 MHz; increasing the contraction
from 81 to 121 states on grid 39 changes J=1 by at most 0.089900 MHz.
Thus kHz convergence and experimental spectral equivalence are not established.
These files provide a traceable Fourier continuation of the available QM data.
