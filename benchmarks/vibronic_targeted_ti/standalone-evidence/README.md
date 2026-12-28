# Standalone refresh and installed qualification, 2 November 2026

Archive: SATI-standalone-0.1.0rc8-20261102-linux-x86_64-py311.tar.gz
Scientific revision: d8927c69. The exporter reads committed sources only.
SHA256: faf66e06583454c3f7958b68909ca4b798859992fe9d8b4a2b9255d3f70775a7

The 23-component source closure and 48-wheel Linux x86_64 / CPython 3.11 kit
contain all current targeted-selection modules and the new complete example.
All 24 third-party wheels have the same names and hashes as the previously
qualified release; no dependency update is introduced by this refresh.

On oracle.sns.it a new venv installed the package with --no-index and passed
pip check. Installed imports resolve exclusively inside that venv; ten latest
extension source files match the frozen export byte for byte. All 165 original
scientific regressions and all 17 targeted extension checks pass. A newly
compiled C++ executable runs the two-window finite-temperature ECD example:
881 physical transitions, positive-bank recoveries 99.9264% and 99.0042%,
and all requested signed-observable profile goals satisfied. Checkpoint replay
preserves every state label and strength exactly. The retained ESALC example
still has maximum independent TI/TD correlation error 1.8898e-12.

The source request, runner, README, full profile/transition exports, assignment
report, checkpoint and qualification logs are included in the distribution.
The large release artifact is stored outside Git; distribution.json identifies
its bytes and hash. Building the native executable requires a compatible C++17
compiler and BLAS/LAPACK, as documented in the release README. Electronic
executables are external and no new electronic job is run by these checks.
