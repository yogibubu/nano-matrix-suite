# Molecular analytic-Hessian connection, 22 October 2026

This report supersedes the missing-producer status recorded by the preliminary
VG investigation in `../tda_vibronic_20261022/`. The molecular producer now
connects complete relaxed second matrix derivatives to the existing TDA root
Hessian layer, including ALPB configured as for the ground state.

The calculations run in the isolated Oracle snapshot
`/example/compute-workspace/MATRIX-runs/tda-vh-analytic-20261022-v1`. The native Linux extension
was compiled there from the matching C++ source. The ordinary Oracle checkout
is untouched. Source and binary hashes are retained in `source_hashes.json`.

## Molecular qualification

`run_molecular.py` evaluates distorted formaldehyde in closed-shell and
triplet-reference SF-TDA forms, using full and selected spaces, explicit
rejected-space downfolding, water ALPB and hexane ALPB. The downfold case uses
a deliberately high PT inclusion threshold to keep external configurations
out of the variational space and differentiate their lowering explicitly.
The native excitation-energy sign is not an accuracy criterion in this
derivative-consistency qualification.

Every reported matrix is the complete **total-state** analytic Hessian.
Its raw reciprocity and translation behavior are recorded. Two independent
nuclear directions compare its action with reconverged analytic-gradient
differences at 0.003 and 0.0015 bohr. The geometry/canonical occupations are
otherwise fixed; the displaced selected configuration signatures are checked.
An additional action after displaced evaluations checks reuse of the frozen
reference. Unqualified fixed point-charge embedding is explicitly rejected.
This is a bounded scientific calculation, not a general regression-suite run.

`molecular.json` contains all residuals and gates; raw matrices are the `.npz`
files. `run_derivative.py`/`derivative.json` retain the earlier one-direction
development diagnostic, distinct from the final source-qualified campaign.

## Historical VH pilot status

`run_vh.py` uses the actual analytic excited-state Hessian in a frozen
mass-weighted Cartesian chart for a native VH handoff to TRINITY/SATI.
The water pilot checks the predefined native roots for positive excitation,
nonzero dipole, positive final curvature and a positive quadratic origin.
Its rejection records are retained in `water_vh/selection.json`; negative
curvature is never replaced by its absolute value or by S0 curvature.
A successful molecular Hessian qualification is therefore distinct from a
bound, physically appropriate VH spectral example. The earlier backend VG
spectrum remains preliminary and is not promoted as a VH result.

The production API and derivation are described in
`packages/matrix-gfn2/ANALYTIC_TDA_HESSIAN.md`.

## Completed molecular VH follow-up

The subsequent pyrazine S1 application in
`../tda_vh_case_audit_20261022/` has 24 positive curvatures in both vacuum and
ALPB water and complete numerically qualified VH-FCHT spectra. Its absolute
line energies use a fixed prior posterior offset only; the native gradient
and Hessian are unchanged. This supersedes the application gap at the time
of the water pilot, without changing the seven-case derivative results.
