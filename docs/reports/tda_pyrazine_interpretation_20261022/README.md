# Pyrazine: experiment, band assignments and frequency/rotation separation

All new spectral calculations and mode analysis run on Oracle in
`/example/compute-workspace/MATRIX-runs/tda-vh-vacuum-water-20261022-v1`.
No production calculator, optimizer or fitted parameter is changed.

## Assignment correction after the S1-minimum audit

The earlier identification of the lowest B2g mode as nu5 is withdrawn.
The 517 cm^-1 experimental marker remains an unassigned B2g band; it is
excluded from assigned-frequency error rows. The two computed B2g branches
are reported by rank, with explicit mode overlaps in the follow-up
`../tda_pyrazine_s1_minimum_20261022/assignment_audit.json`. The 2025
primary study (DOI 10.1063/5.0280659, Appendix) discusses historical
4/5 label inconsistencies. The B1g=10a assignment is uniquely established
by its rank-one vibrational symmetry subspace. AH at the S1 minimum,
reported in that follow-up, supersedes VH as the experimental comparison.

## Experimental comparison

Primary source: Fujii, Kitamura and Mikami, JCP 113, 8000–8008 (2000),
DOI 10.1063/1.1315359, page 8001. Source URL and retrieved-file SHA256 are
in experimental_source.json. The copyrighted paper is not redistributed.
Bare pyrazine origin: 30876 cm^-1. Offsets 10a=383, 2x16b=467, 5=517,
6a=583 cm^-1. These are discrete published anchors, not digitized profiles.
The assisted MPI detection suppresses some bands; no quantitative absorption
intensity ratios or profile RMS can be inferred from that experiment.

The unchanged common posterior energy offset leaves a vacuum origin error
of -0.46014 eV (native), -0.45686 eV (scaled). The native 6a spacing is close
(576.1 versus 583 cm^-1), but the lowest B1g local curvature is 768.3 versus
383 cm^-1 for experimental 10a. Scaling does not cure either discrepancy.
Local vertical Hessian frequencies are not optimized anharmonic S1 spacings.
No ALPB-water experimental validation or refit is claimed.

## Assignments

modes.csv contains all 24 modes x raw/scaled x vacuum/water, with D2h
characters, out-of-plane mass fraction, d_k^2/2 displacement measure,
matched initial-mode HT diagnostic and single-mode TI fundamental/overtone
strengths. Axes: X normal to the plane, Y along the local x axis, Z along N–N.
Wilson counterparts are selected as the lowest frequency within each symmetry,
not nearest to the experimental frequency. Those labels remain tentative.
Initial-mode HT fractions are diagnostics after maximum-overlap matching,
not a decomposition of the final TI spectrum; use bands.csv for exact line
FC/HT/interference components and mode occupations.

The main FC progression is m4 (Ag, 576.1 cm^-1, S=.460), with m15 and m20
(Ag) and their combinations. At 0 K the m4 line has 17.294% of the exact
integrated strength. The B2g m3 and B1g m7 fundamentals are HT active and
have .081% and .127% of the total strength. Signed interference enhances
m4 and suppresses m20; it is never clipped or added incoherently.

## Frequency versus rotation

run.py constructs F_parallel=L0 diag(lambda1_matched) L0^T. The Hungarian
assignment maximizes the sum of absolute S0/S1 eigenvector overlaps.
This retains the exact full-VH eigenvalue set but aligns its axes with S0.
The gradient, vertical energy and Cartesian dipole fields stay fixed.
Quadratic relaxation, displacements and normal-coordinate property
transport are recomputed. Path: VG -> parallel -> full VH.
The second step changes orientation at fixed frequencies, including the
resulting displacement/relaxation; it is not an artificial J replacement
at frozen displacement. These are path-dependent sensitivities, not an
additive or unique partition of errors.

Native frequency-step shape contrasts: .202/.171 (vacuum/water) at 0 K,
.533/.494 at 300 K. Rotation: .042/.045 and .045/.042. Native origin steps:
-89.82/-86.02 meV for frequencies, +2.64/+2.70 for rotation.
Scaled fields confirm this ordering. Shape contrasts subtract each calculated
origin, without fitting peaks or renormalizing intensities.

All four intermediate fields retain 24 positive curvatures and the VH
frequencies within 4.6e-12 cm^-1. Their mode maps are orthogonal within
9.3e-15. Eight thermal cases (0/300 K) have converged TD windows, zero-time
errors <4.5e-15 and step-halving relative integral differences <9e-16.
The original native/scaled VG/VH models retain their independently
qualified TI sums from ../tda_vh_comparisons_20261022. The new parallel
models have TD time-step/window diagnostics, not independent TI certification.

## Reproduction

Use the same Oracle isolated snapshot and existing SATI_SOURCE as in the
preceding comparison report. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1,
/example/compute-workspace/.venvs/matrix/bin/python, SATI workers=8. Run run.py separately
with --environment vacuum and --environment water, then analyze.py.
The latter requires the existing NumPy/SciPy/Matplotlib; no new production
dependency is introduced. Field inputs and full TI occupation arrays are
read from the previous two archives. TD settings: sigma=80 cm^-1,
1024 fs, .25/.125 fs and 4097/8193 points. All component densities are kept.

summary.json, experimental_anchors.csv, modes.csv, bands.csv,
separation.csv, intermediate models/fields, full TD arrays/metadata and
interpretation.pdf/png provide the result. manifest.json pins every output.
The main manuscript contains the scientific comparisons and the corrected
AH experimental interpretation; SI S9.4 records this earlier protocol.
