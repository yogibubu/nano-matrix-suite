# nano-MATRIX 0.1.0rc8

Build and install the suite from the [public source checkout](../../README.md#install-from-source).
The standard install includes NEO and the three xTB inference weights. LINK
runs the correction when requested with `--geometry-correction`. The
[NEO manifest](../../packages/matrix-neo/src/matrix_neo/models/manifest.json)
records the SHA-256 of each NumPy weight and its source checkpoint. HPCS2 uses
an externally supplied ensemble.

## Verification and data

MATRIX CI checks the installed packages, standalone distributions and
portable tests. LOCK checks native parity on Linux and macOS and reruns the
curvilinear metric on the archived formic-acid-dimer geometries. Its portable
check audits the recorded decision on convergence. Recomputing the splitting
requires the original PhysNet sampling plan and energies, identified by SHA-256
in the [historical report](../reports/lock_fad_multidimensional_qualification_20261018.json).

The [archive and replay manifests](../SCIENTIFIC_DATA.md) record the data kept
outside the checkout. The [bibliography](../../bibliography/README.md) links to
publisher copies. Separately licensed material retains its upstream terms.
For example, the [Wagner regression fixture](../../tests/fixtures/wagner2013/README.md)
records the terms and checksums for the supporting information.
