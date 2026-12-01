# Formic acid ESALC-I/ESALC-C comparison

Both the monomer and cyclic dimer are optimized anew at B3LYP-D3BJ/6-31G*.
The electronic backend is the local G16.C02-compatible GDV executable.
Reference inputs and formatted checkpoints are in each molecule's `reference/`
directory. No result from the older diffuse-basis monomer benchmark is reused.

`compare.py` executes the versioned KeyMaker
`trinity-esalci-gvpt2-ir-smith-metric-eckart.v5` action. SMITH supplies the
frozen full-rank R/A/D Wilson chart and analytic Cartesian B prime. The chart
is automatically Eckart aligned. TRINITY forms analytic G prime and obtains
the complete mixed G double-prime tensor by differences at positive and
negative displacements along *one normal mode at a time*. Electronic
Hessians and analytic dipole Jacobians use the same single-mode stencil.
The fixed dimensionless step is 0.16. Internal geometric derivatives may
evaluate the chart at combinations of coordinate increments; these points
never trigger additional electronic calculations.

The v5 protocol checks harmonic ESALC-I/ESALC-C frequency and IR identity
against the same Cartesian Hessian and dipole Jacobian. The monomer uses
up to three quanta and the dimer up to two. Resonant edges are selected
over all normal modes using TARS automatic Fermi criteria (200 cm-1
and Martin test at least 1 cm-1); only the connected components are
diagonalized. For the dimer, 2Q states are screened by the same tests
before assembling the explicit GVPT2 basis; all 24 fundamentals are retained.
The versioned single-mode protocol does not claim complete
Darling-Dennison coverage because it does not acquire the full F4 tensor.
All fundamental frequencies and IR intensities are reported for both
systems; connected resonance partners are retained in the spectrum.
Each accepted molecular symmetry operation is checked at the reference and
at the displaced geometry. When it maps a non-totally-symmetric mode's
negative point to its positive point within 1e-8 angstrom, the Cartesian
gradient, Hessian and dipole Jacobian are transformed instead of recomputed.
The same electronic-point rule applies to ESALC-I and ESALC-C; their kinetic
treatments remain distinct. Each completed mode also writes restartable COO
records for F3, F4, G prime, and G double-prime, using four indices and one
value per entry. The reference field, chart, method, step and acquisition
source code enter the record signature. No coefficient threshold is applied.
Point calculations are cached by exact route and Cartesian geometry.

Run `python compare.py monomer` or `python compare.py cyclic_dimer` from this
directory after supplying GDV and `formchk` on `PATH`. Use `--metric-only`
to check the frozen SMITH rank and analytic B prime without new electronic
points.
Use `--cache-only` to check or resume exclusively from existing electronic
points; this option fails at the first missing point instead of launching QM.
For a common-gauge VP2TD control, run
`python compare.py monomer --cache-only --gauge-control`. This geometry-only
step constructs the quadratic and cubic ESALC-I-to-C chart connection,
transports the force field and D1/D2/D3 through second order, and re-solves
the same selected Fermi polyads. It reports native and transported root
differences as well as the transported fundamental IR difference. The
control returns JSON to standard output without replacing `comparison.json`.
On the saved monomer points, the mode-5 polyad root difference falls from
2.8000 to 0.1051 cm-1, and the maximum difference over the nine fundamentals
after transport is 0.2416 cm-1 and 0.2389 km/mol in IR intensity. These are
finite-order and single-mode-stencil residuals; the diagnostic does not
partition those two sources. The same code path accepts the cyclic dimer.
Its previously missing point was acquired on Oracle, and the complete
single-mode stencil is now cached. The 24-mode second-order gauge transport
lowers the maximum fundamental residual from 5.965 to 0.322 cm-1, with a
largest polyad-root residual of 0.392 cm-1; the maximum transported IR
difference is 0.601 km/mol. The JSON includes the
`matrix-trinity.chart-consistency.v1` assessment: semi-rigid modes use a
0.5 cm-1 frequency tolerance and an IR tolerance of the larger of
0.5 km/mol or 2% of band intensity. Large-amplitude modes require a DVR
diagnostic and report their coupling norms separately.
The mode-12 IR diagnostic swaps the common-gauge field and dipole
derivatives independently. The 0.601 km/mol residual follows the field:
an F4-only substitution shifts the band by -0.594 km/mol, while the
G-double-prime shift is -0.006 km/mol and the dipole-surface exchange is
about 0.001 km/mol. This localizes the residual to the quartic part of
the reduced single-mode stencil.
Partitioning the F4 difference by index multiplicity shows that the
single-mode-covered F_ijkk entries give the full -0.594 km/mol shift.
The four-distinct-index entries give less than 1e-6 km/mol for this band,
despite a larger tensor-difference norm. This conclusion applies to mode 12,
not automatically to other bands.

`archive_stencil.py` creates and verifies a deterministic archive of both
complete electronic point caches and their reference GJF/FCHK files. The
archived copy for this benchmark is
`manuscripts/TRINITY-coupled-oscillators/data/formic_electronic_stencil_v1.tar.gz`,
with per-file and archive SHA-256 values in the adjacent manifest. It contains
109 monomer and 101 dimer electronic points. Derived mode contributions are
regenerated from these points. Run `python archive_stencil.py ARCHIVE MANIFEST
--verify` to check the saved archive without executing QM.
KeyMaker protocol `trinity-chart-evidence-validation.v1` checks the same
archive and manifest, including every member checksum. Its validated record
is `data/formic_chart_evidence_keymaker_v1.json` in the manuscript repository.
For a declared large-amplitude mode, the same action requires a passing DVR
assessment with source checksums; the glycine-I torsion is checked separately
in `data/glycine_torsion/chart_evidence_keymaker_v1.json`.
