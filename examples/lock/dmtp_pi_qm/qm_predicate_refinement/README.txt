DMTP: refinement of native two-LAM LOCK spectra with QM predicates
=================================================================

Inputs and model
----------------
The 44 converged full-basis GDV observations, invariant Fourier surface, and
ORACLE-derived sectors are those of ../fourier_invariant and ../fourier_spectrum.
No new electronic-structure calculation is required. The original observations
and the 17 nonconverged scan points are not modified.

The experimental input is Table S5 of DOI 10.1039/C5CP03513A: 157 included lines;
the source-excluded line stays excluded. Five quartic centers use the calculated
MP2/6-311++G(d,p) column of Table S6(a), not its experimental fit columns.
The equal 0.002 MHz weighting scale is declared explicitly. The source does not
provide individual standard uncertainties for these observations.

The final model family has 16 dimensionless parameters: three rotational metric
corrections, diagonal and off-diagonal internal kinetic scales, three rho scales,
three independent invariant scalar Fourier field scales, and five Watson A/Ir
quartic scales. The existing native operators and compiled coupled assembly are
reused. The model has no molecular-name branch or individual line correction.
Separate kinetic scales require a signed-permutation action on LAM coordinates;
the evaluator checks that assumption and kinetic positivity. Independent
principal-axis corrections also require invariant axis projectors.

The fitted Hamiltonian is effective: varying its tensors independently does not
claim a unique refitted Cartesian geometry. The geometric potential U_w remains
part of the kinetic operator scaled by the diagonal F factor. The original 9x9
QM sampling cannot distinguish sixth from third torsional harmonics; no
independent sixth-harmonic QM information is invented.

Predicates and optimizer
------------------------
All centers are QM scales of one. Assumed relative modeling widths are 3% for
R, 5% for diagonal F, 50% for cross F, 10% for rho, 20% for invariant potential
fields, and 100% for MP2 quartics. These are not calibrated QM statistical errors.
Formal covariance is conditional on these widths and the equal line weights.

The evaluator uses cached contracted operator components, four independent
Hamiltonian block workers, compiled C++ assembly, subset diagonalization, and
analytic Hellmann--Feynman derivatives. A Jacobian requested after frequencies
reuses their eigenpairs; the Oracle check gave identical frequencies and
derivatives, with the derivative call reduced from 1.139 to 0.134 seconds
(49 functions per sector; excludes basis construction). BLAS uses one thread
per worker. The
nonlinear driver uses SciPy TRF with an exact SVD subproblem, the same optimizer
family already used by LOCK LAM fitting. State identities follow one-to-one
eigenvector overlaps at accepted steps; observations do not choose labels.
Accepted parameters are checkpointed atomically. Continuations start from the
last accepted result. Historical attempts are retained separately.

Validation design
-----------------
A deterministic hash of the six rotational quantum numbers assigns all torsional
components of a transition together: 130 training and 27 held-out lines. The
experimental frequencies do not enter the split. The 16-parameter model family
was fixed before inspection of its held-out residuals. A subsequent all-line fit,
if present in the completed report, is a separate calibration and is not an
independent validation. Contraction, grid, and Jacobian checks are recorded in
report.json and their underlying JSON artifacts.

Parameter-table conventions
---------------------------
QM_vs_fitted_parameters.csv gives initial QM and final all-line fitted values,
units, percent changes, formal conditional errors, and predicate pulls.
A/B/C refer to the rotational metric at the QM minimum. F values are grid means;
rho values are RMS amplitudes across the grid and both torsions in the common
principal frame. Full field signs and angular dependence are retained in the
Hamiltonian. They are not all constant spectroscopic parameters.

The normalized Fourier fields in this coordinate convention are:
  phi1 = sqrt(2) cos[3(q1-q2)]
  phi2 = sqrt(2) cos[3(q1+q2)]
  phi3 = cos(3 q1) + cos(3 q2)
Their equivalence to the ORACLE PI projections was checked to <1e-14.
The potential is its unchanged constant plus c_phi1*phi1 + c_phi2*phi2 +
c_phi3*phi3. The one-top V3 = -2*c_phi3 is also listed as a derived quantity,
not an additional fit parameter or the full barrier on every two-top path.

Completed results
-----------------
130-line training RMS:                  2.813873 kHz
27-line held-out prediction RMS:        3.542534 kHz
157-line final calibration RMS:         2.914216 kHz
Largest final absolute residual:       11.055695 kHz
XIAM rounded Table S5 residual RMS:      1.747756 kHz (same 157 lines)
The last number is the unweighted RMS of the tabulated residuals, not the
published degrees-of-freedom-adjusted fit standard deviation. Native LOCK does
not yet match that reference residual. No full spectral equivalence is claimed.
Both fits stopped by the step tolerance, with no active parameter bounds.
The final exact linearized step would change a frequency by at most 0.226 Hz;
its predicted objective reduction is 3.84e-7 on an objective of 356.63.

Maximum included-frequency changes at the final parameters:
49 -> 81 original-QM LAM functions per cyclic sector: 125.419 Hz
45 -> 51 DVR points per torsion, with 81 functions:     0.137 Hz
Original-QM -> fitted-potential/metric contraction:     0.292 Hz (81 functions)
Independent endpoint evaluation reproduces the saved frequencies exactly.
Final directional analytic-Jacobian errors are below 2.3e-8 relative.
The full-line RMS with 81 functions is 2.914860 kHz.

The largest standardized displacement from a declared QM predicate is delta_K:
0.0390 -> 0.221029 kHz, or 4.667 assumed predicate widths. The two weak mixed
Fourier coefficients and rho_c remain strongly prior dependent, as shown by
the conditional covariance. The widths themselves were not calibrated or
validated by this exercise. Improved agreement of low-lying frequencies does
not establish an independently determined complete torsional surface.

Reproduction
------------
Run from the repository root with the C++ extension built for that interpreter.
The isolated Oracle runtime and binary hashes are recorded in oracle_runtime.json.
All commands use OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.
The positional inputs to tools/validation/refine_lock_pi_scan.py are:
  examples/lock/dmtp_pi_qm/fourier_invariant/lock_surface_grid51.npz
  tests/fixtures/lock/dmtp_qm_quartic_s6.json
  examples/lock/dmtp_pi_qm/fourier_spectrum/comparison.json
  tests/fixtures/lock/dmtp_g36_table_s5.csv
  examples/lock/dmtp_pi_qm/fourier_spectrum/report.json
  <fresh output directory>
For a final-calibration continuation add:
  --states 49 --workers 4 --iterations 160 --independent-F-cross
  --validation-fraction 0
  --start-fit examples/lock/dmtp_pi_qm/qm_predicate_refinement/training/fit.json
  --basis-model examples/lock/dmtp_pi_qm/qm_predicate_refinement/training/model.json
For independent evaluation replace --start-fit with --evaluate pointing to the
saved all_lines/fit.json; change --states or the grid input as appropriate.
For the basis response check add --recontract pointing to that same fit.
For training use the default validation fraction 0.2.

--resume reads the last accepted checkpoint in the same output directory. The
current driver fingerprints the grid, contraction dimension, basis arrays,
operator sources, physical inputs and predicates, and rejects changed inputs.
--start-fit explicitly continues the saved parameters into a new calculation.
The saved producer.py is the source used for the reported fits; the current
repository driver also records the expanded checkpoint fingerprint. Its
independent endpoint/Jacobian comparison is saved in validation/current_driver.

Rebuild the CSV and JSON reports locally with:
  python examples/lock/dmtp_pi_qm/qm_predicate_refinement/build_report.py
The report build performs only artifact analysis, not a new Hamiltonian fit.
