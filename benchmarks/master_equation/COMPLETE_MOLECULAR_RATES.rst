Molecular statistical assembly and pressure calculation
======================================================

These drivers consume the acquired OH + methanol fields, qualified analytic
LAM fits, frozen Wang--Landau measures and archived transmission functions.
They do not acquire electronic points or angular configurations.

Run numerical work only on the verified Mac Studio. Set MATRIX_ME_RUN_ROOT
to the isolated calculation directory, whose molecular/complete_rates_input
contains the archived channel inputs and runtime owners. The host check is
performed before any numerical assembly. The source trees under packages/
and molecular/coordinate_owner/packages provide the shared numerical owners.

Sequence
--------

1. prepare_complete_complex_sam.py restricts the existing field and induced
   metric to twelve SAM, excluding the six independently treated LAM.
2. sample_complete_complex_sam.py resumes the frozen Wang--Landau measure.
3. assemble_complete_complex_density.py combines the conditional SAM,
   six LAM spectra and external rotation, checking canonical moments.
4. complete_CH_microcanonical.py --shard 0 through --shard 3 calculate the
   four independent parts of the archived 512-pair torsional correction.
   Run these on one host. The exact driver/input identity protects each
   checkpoint; do not replace an original driver during a calculation.
5. collect_complete_CH_microcanonical.py combines the finished parts with
   the regularized spectral completion and rotation.
6. complete_capture_flux.py combines the frozen free-fragment statistics
   with centrifugal partial waves on the acquired radial analytic fit.
7. complete_pressure_rates.py --step 6.25 solves the shared master equation
   in Ar. The common XYZIN input contains the complete numerical request.
   The --step, --maximum and --alpha options specify finite controls.
8. report_complete_pressure_rates.py compares the explicitly saved control
   cases and writes the rates table and qualification record.

verify_complete_statistics_owners.py checks the optimized rotor spectrum
against the full resident Hamiltonian and the positive convolution against
its original level-by-level operation. It does not test physical accuracy.

Scientific scope
----------------

The channel Hamiltonians and approximations are recorded in each XYZIN
request. A numerical assembly certificate does not qualify the physical
capture model or estimated collision parameters. The pressure calculation
therefore retains numerical_diagnostic status. It provides long-time
product/return yields and does not introduce a stabilization sink.

The result directory is
docs/reports/chemical_master_equation_20261101/complete_rates/.
The original calculation checkpoints remain on the remote host.

Adjusted Stanton barrier comparison
----------------------------------

molecular_barrier_controls.py records the exact printed components and
recomputes C-H transmissions. Run prepare_stanton_adjusted_OH.py
--prepare-oh for the O-H electronic-reference replacement. Add
--stanton-adjusted to the C-H parts/collection and pressure drivers to
select the separate corrected-barrier outputs. The final finite comparison
uses --step 6.25, with --step 12.5 as its grain control.
report_stanton_adjusted_rates.py publishes the paired results and verifies
that all nonbarrier master-equation inputs are unchanged. Original
calculation and sampling checkpoints are retained.

One-parameter 298 K calibration
------------------------------

calibrate_methanol_reference.py fits a single additional common barrier
increase to 0.95e-12 cm3 molecule-1 s-1 at 298 K and 1 bar Ar. Each private
trial reuses the acquired fields and frozen sampling, recomputes the two
transmissions and 512 torsional pairs, and solves the same master equation.
At most three trials are permitted, with an added offset no larger than
0.4 kJ/mol. Completed source calculations and trial checkpoints are retained.
report_calibrated_methanol_reference.py publishes the selected parameter and
full temperature series. The fitted point is explicitly identified as a
calibration point, not an independent molecular-accuracy test.
