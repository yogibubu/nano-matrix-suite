DMTP: PI-constrained QM-to-LOCK assigned prediction comparison

Completed scope
---------------
The unchanged 44 full-electronic-basis converged GDV points are represented by
Fourier models. Seventeen unconverged points and twenty rank-reduced electronic
basis calculations are excluded; they are not overwritten or corrected.
The group and signed affine coordinate action come from geometry/SMITH audits.
A group-invariant scalar fit and an equivariant Cartesian geometry fit enforce
physical constraints on the interpolation model, not on the raw observations.
The geometry constructor derives a constant proper rotation representation
from an invariant planar scaffold. It explicitly rejects nonplanar scaffolds;
this qualification utility is not a general nonplanar-frame implementation.

Production components reused
----------------------------
Cartesian metric/Schur reduction (including U_w), FFT momentum applications,
LAM operator contraction, compiled C++ coupled Hamiltonian assembly and native
asymmetric-top reference assignments. Cyclic orders and representative sector
orbits are obtained from the supplied ORACLE actions. No molecule name or
spectroscopic frequency enters those algorithms.
The current extension was compiled in an isolated Oracle calculation directory.
The installed Oracle checkout and environment were not modified.

Assignments
-----------
The published cycles a=(1 2 3), b=(4 5 6), from main article Table 1 footnote a,
are matched to ORACLE permutations. Their coordinate translations determine
00/01/11/12 without choosing a frequency-based mapping. Table S2 atom ordering
is retained. Mixed asymmetric-top parents are followed by adaptive overlap
continuation, from H0=diag(E_LAM)+H_rigid to the full coupled Hamiltonian.
All requested Ka<=5 labels pass tracking; higher-K unused labels are not all
certified. The endpoint indices agree across both grids and both contractions.

Results
-------
158 published observations retained; the source-excluded observation remains
flagged. The comparison uses the same 157 observations as the primary fit.
J=0..7, grids 45x45 and 51x51, 49 and 81 LAM functions PER cyclic sector.
Maximum change of included transition frequencies:
  grid:        0.275671482 Hz
  contraction: 94.222836196 Hz
Unrefined QM prediction RMS: 121.505497112 MHz.
Largest absolute prediction error: 264.568960485 MHz.
There are zero experimentally optimized parameters. These numbers are not the
published XIAM fitted residuals and do not assert experimental reproduction.

Scientific limits
-----------------
The original 9x9 scan has only four symmetry-inequivalent grid orbits.
Sixth and third torsional harmonics alias on that sampling. The point-deletion
errors (potential 0.00316584 cm^-1; geometry 8.61623e-6 angstrom) measure
consistency with other sampled symmetry partners. They are not independent
bounds on unmeasured orbits, higher harmonics, or spectroscopic accuracy.
Geometric and kinetic symmetry is checked on the interpolated model; the
interpolated missing points are not independent QM calculations.
Additional small-amplitude vibrational averaging and a spectroscopic refinement
are outside this completed unrefined-prediction comparison.

Artifacts
---------
comparison.json: input hashes, cycle mapping, convergence and residual statistics.
assigned_predictions.csv: all source rows, native predictions and residuals.
report.json: sector spectra and production eigenpair residuals on Oracle.
tracking.json: adaptive parent-correlation histories and overlap checks.
oracle_runtime.json: source/binary hashes and numerical library versions.
producers/: snapshots of the qualification scripts.
../fourier_invariant/: constrained Fourier coefficients, native surfaces,
  PI actions and kinetic covariance diagnostics.
Native contraction caches remain available in the Oracle directory recorded in
oracle_runtime.json, under results/ and tracked/.

Reproduction (repository root)
------------------------------
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/validation/qualify_lock_invariant_scan.py examples/lock/dmtp_pi_qm/fourier_corotating examples/lock/dmtp_pi_qm/fourier_continuation/affine_action_audit.json examples/lock/dmtp_pi_qm/fourier_continuation/pi_action.json examples/lock/dmtp_pi_qm/fourier_invariant --grids 45 51
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/validation/solve_lock_pi_sectors.py examples/lock/dmtp_pi_qm/fourier_invariant examples/lock/dmtp_pi_qm/fourier_continuation/affine_action_audit.json results --grids 45 51 --states 49 81 --jmax 7
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/validation/solve_lock_pi_sectors.py examples/lock/dmtp_pi_qm/fourier_invariant examples/lock/dmtp_pi_qm/fourier_continuation/affine_action_audit.json tracked --grids 51 --states 49 --jmax 7 --track-max-ka 5
python tools/validation/compare_lock_pi_lines.py results/report.json tracked/report.json examples/lock/dmtp_pi_qm/fourier_continuation/pi_action.json examples/lock/dmtp_pi_qm/fourier_continuation/affine_action_audit.json tests/fixtures/lock/dmtp_g36_label_convention.json tests/fixtures/lock/dmtp_g36_table_s5.csv comparison
