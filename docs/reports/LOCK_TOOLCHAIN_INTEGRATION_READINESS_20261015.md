# LOCK toolchain integration readiness — 2026-10-15

## Scope

This integration combines the LOCK rovibrational branch with the pending local
developments present in the main nano-MATRIX checkout. The imported work spans
GFN2, ARCHITECT/ZAFF, DVR, TRINITY, PDVCI, LINK, ORACLE, GUI support,
benchmarks, scientific fixtures and validation reports.

The source checkout was captured before integration as an immutable snapshot:

- source HEAD: `46112141bf15cf278e222f1a4798dfcc1e25285f`;
- snapshot entries: 1,225;
- manifest SHA-256:
  `a6c7900bc7a75b8e82e0aeb9f3b87be9f6e2fd24fd907f7315149f6e83c39ed9`;
- integration base: `46112141bf15cf278e222f1a4798dfcc1e25285f`.

The deterministic import applied 1,120 new files, 66 complete tracked-file
updates and two clean three-way merges. Twenty-one files were already
identical. Nine tracked conflicts and seven new-file collisions were resolved
by retaining the newer LOCK public contract while preserving compatible
changes from the source checkout.

## Public LOCK contract

The supported user surface is:

- command family: `matrix lock`;
- large-amplitude scan command: `matrix lock tunneling esalc-scan`;
- Python package: `matrix_rovib` with the automatically compiled
  `matrix_rovib._lock_native` extension;
- artifact namespace: `matrix.lock.*`;
- large-amplitude coordinate name: ESALC.

The generated LOCK command help, user guide, artifact index and schemas do not
publish SONIC or WMS names. Historical implementation references to the
vendored WMS-Rot numerical source remain confined to the architecture decision
record and private compatibility modules. Existing SONIC APIs owned by
SMITH/LINK/TRINITY remain valid for those separate coordinate workflows.

## Package and artifact checks

The integrated tree was exercised in a clean Python 3.11 environment on macOS
arm64.

- 40 release packages passed isolated import checks.
- A coherent 40-wheel MATRIX wheelhouse was built and installed without source
  paths.
- Native extensions for LOCK, GFN2 and ZAFF loaded from the installed wheels.
- `matrix lock --help` and `matrix lock tunneling esalc-scan --help` exposed no
  SONIC/WMS terminology.
- The LOCK Zenodo validation for DOI `10.5281/zenodo.23365308` passed.
- LOCK/DVR tests passed: 12 LOCK tests, 3 LOCK CLI tests and 106 combined
  DVR/CLI tests.
- The portable CI test selection passed with 479 passed, 5 skipped and 1
  deselected.
- The modified and newly integrated test modules passed with 422 passed and 76
  skipped.
- The PDVCI reference-fixture tests passed with 9 passed.

The standalone builders were first run from dirty integration inputs as a
pre-commit diagnostic and then repeated in standard clean-tree mode from local
commit `b73be8a42`:

| Builder | Clean-install result | Wheels | Forbidden cache files |
| --- | --- | ---: | ---: |
| ORACLE | PASS, including all scientific examples | 8 | 0 |
| SMITH | PASS | 23 | 0 |
| MORPHEUS | PASS, including the semiexperimental example | 23 | 0 |

The builders stage source projects in temporary directories and exclude build
trees, bytecode, caches, egg metadata and previously compiled extensions.

## Release status

The release is intentionally withheld. No branch has been pushed. The complete
integrated tool set is committed locally and the standard clean-tree release
builders pass; publication remains deferred until the branch can be pushed and
the cross-platform CI gates can run.

Linux execution has not been reproduced locally because this host has no
Docker, Podman, Colima, Lima or nerdctl runtime. The dedicated Linux and macOS
CI jobs remain the final cross-platform gate after the branch is eventually
authorized for push.
