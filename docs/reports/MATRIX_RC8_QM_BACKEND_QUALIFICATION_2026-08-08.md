# MATRIX rc8 real QM-backend qualification — 2026-08-08

## Contract

`tools/audit/qualify_qm_backends.py` executes actual electronic-structure programs
through the MATRIX writer, launcher, parser and LINK optimizer contracts. It
does not use simulated executables for successful stages and does not report
an unavailable backend as skipped.

Each requested backend must pass:

1. a real finite energy and Cartesian-gradient calculation;
2. an intentionally missing-executable failure with a preserved diagnostic;
3. a real one-coordinate LINK minimum optimization from a displaced H2
   geometry;
4. a positive, finite and symmetric stretch Hessian obtained by central
   differences of real backend gradients; and
5. a finite symmetric 6 by 6 native Hessian when the capability registry
   declares an analytic Hessian for HF.

H2 is deliberately only the inexpensive execution probe. It does not replace
the representative molecular scientific suite or backend-specific accuracy
benchmarks.

## Qualified backends

| Backend | Host | Point E/G | LINK optimization | Numerical Hessian | Native Hessian | Controlled failure |
| --- | --- | --- | --- | --- | --- | --- |
| GDV | ORACLE Linux x86_64 | passed | passed, 5 evaluations | passed | passed | passed |
| ORCA | ORACLE Linux x86_64 | passed | passed, 5 evaluations | passed | passed | passed |
| xTB | ORACLE Linux x86_64 | passed | passed, 5 evaluations | passed | passed | passed |
| Molpro | ORACLE Linux x86_64 | passed | passed, 5 evaluations | passed | not declared | passed |
| MRCC | ORACLE Linux x86_64 | passed | passed, 5 evaluations | passed | not declared | passed |
| eT | ORACLE Linux x86_64 | passed | passed, 4 evaluations | passed | not declared | passed |
| PySCF | macOS arm64 | passed | passed, 5 evaluations | passed | passed | passed |

All seven optimizations converged to physically plausible H-H distances. The
HF/STO-3G implementations in GDV, ORCA, Molpro, MRCC and PySCF agreed on the
optimized distance to the displayed precision of the qualification report;
xTB and eT used their declared native model/basis contracts.

The real ORCA Hessian artifact contains six raw Cartesian frequency records.
The invariant layer now retains exactly one vibrational mode for this linear
diatomic and records both counts in provenance. The same geometry-derived rule
is covered for homonuclear and heteronuclear diatomics, linear polyatomics and
nonlinear molecules; it is not keyed to H2 or to any molecule name.

## MRCC availability on ORACLE

MRCC was present at `/opt/MRCC/2023-08-28.binary/dmrcc` but disabled in the
persistent program profile. Both the MATRIX and compatibility Keymaker
profiles now enable that executable and resolve `MATRIX_HOME` to the same
`~/MATRIX` deployment. A fresh host snapshot advertises `mrcc` and
`QM_PROVIDER_MRCC`; the real MRCC qualification then passed.

Pre-change environment JSON and shell profiles are retained on ORACLE with
the suffix `.pre-mrcc-20260808`.

## Artifacts

- ORACLE report:
  `~/MATRIX-qualification-artifacts/b35cdf8a-20260808/qm-backends-oracle.json`
- ORACLE checksum:
  `~/MATRIX-qualification-artifacts/b35cdf8a-20260808/qm-backends-oracle.json.sha256`
- ORACLE native work products:
  `~/MATRIX-qualification-artifacts/b35cdf8a-20260808/qm-backends/`
- local PySCF report: `/tmp/matrix-qm-qualification-local-pyscf-v2.json`
- every report uses schema `matrix.qm-backend-qualification.v1` and records
  host, architecture, Python version, repository commit and checkout dirtiness.

The ORACLE checkout used for the run was clean at
`b35cdf8a2b8ae1858c7e33330344dcf07349c0f9`. The PySCF run additionally
validated the branch correction that makes Hessian scripts standalone unless
APOC population enrichment is explicitly requested. The final release commit
must repeat this qualification before tagging.

The licensed Gaussian UFF/HF-STO-3G finite-difference cubic-derivative
qualification was also executed locally on 2026-08-08 with `matrix-gdv`: one
real integration case passed. It is an explicit external qualification rather
than a conditionally skipped deterministic pytest case.
