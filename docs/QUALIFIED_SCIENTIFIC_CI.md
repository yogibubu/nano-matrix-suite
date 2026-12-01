# Qualified scientific CI

The ordinary `MATRIX CI` workflow is the portable checkout gate. It does not
pretend that optional QM executables, native extensions, or scientific
reference archives are present on every runner.

Use **MATRIX qualified scientific checks** (`workflow_dispatch`) when a runner
has been prepared for a specific architecture. The `runner` input should be
the configured label (`oracle` or `mac-studio`); `ubuntu-latest` is useful only
for checking the reference/fallback path. The workflow records ORACLE and
SMITH qualification reports, a host-capability snapshot, and runs the native
contract tests. Enable `include_reference_data` only when the corresponding
optional archive has been installed on that runner.

A skipped native test is an explicit indication that the backend is absent;
it is not treated as a scientific pass. Production submissions still require
the host to be qualified by Keymaker before a QM job is launched.
