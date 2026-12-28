# Same-field molecular Fourier--sine replay

The saved comparison verifies the general LOCK Fourier--sine implementation
at code revision bc83fd5d4 against the archived methoxyacetaldehyde 2D model.
There are no new electronic points. The six A/E line frequencies agree
within 0.075 Hz, the J=0 gap within 0.204 Hz, and the blended E--E
separation within 0.043 Hz. The original 14.8276 kHz experimental RMS is
reproduced.

Extract reference_data.zip from the associated LOCK manuscript evidence
folder methyl_fourier_sine_same_field_20261126 into a reference directory.
On a verified compute host with the LOCK source packages installed, run:

    OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 \
      python replay_general.py reference output

The script uses the archived field-evaluation functions and metric to
write the standard LOCK surface, then calls the general LOCK internal
and rotational owners. Repeating the methyl period preserves the original
quadrature and Fourier sectors. The 192 retained states per sector match
the reference. Saved arrays are reused in an unchanged output directory.
The output requires about 0.9 GB for the reusable internal eigenvectors.

The residual diagnostics use the same output directory. Put
diagnose_residuals.py and diagnose_barrier.py next to the replay script
and run them on the compute host after replay. The first keeps the
internal eigenstates fixed while diagnosing constant shifts in R. The
second performs the two declared +/-1 cm^-1 barrier sensitivity solves.
The scalar sensitivity is a diagnostic; the original molecular prediction
remains the reported result. audit_residuals.py is a lightweight arithmetic
check using the published Table 1 component frequencies.

The general solver agreement, experimental uncertainty and effective-field
sensitivity have separate reports. The corresponding input arrays,
reference archive, comparison table, logs and checksums are in the
manuscript evidence folder.

## Direct check of the finite -3.16 cm^-1 shift

Run verify_barrier_shift.py in the same parent directory as reference and
output. It reuses the archived field and invokes the general internal and
rotation solvers at a barrier of 866.8468226 cm^-1. Existing +/-1 cm^-1
results supply the linear comparison at the same rounded shift.

The direct RMS is 8.560394 kHz versus 8.562470 kHz linearly. The direct
separations are 472.490055, 477.794998 and 493.847715 kHz. This is a
sensitivity check using the shift inferred from the same three doublets.
The original 14.8276 kHz molecular prediction is retained.
