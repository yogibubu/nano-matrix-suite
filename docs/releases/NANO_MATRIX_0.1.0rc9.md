# nano-MATRIX 0.1.0rc9

KeyMaker registers 120 approved protocols and 110 action routes. This release
includes LINK DPCS3–BDPCS3, composite and thermal rotational workflows in LOCK,
radiative cascades in TRINITY, and the two SPARKS routes for continuum response
and fixed-photon photoelectron spectra.

## Install from release wheels

Choose the wheelhouse for the interpreter and architecture, or build from the
[source checkout](../../README.md#install-from-source). The release wheelhouses
contain the nano-MATRIX packages. Installation retrieves their third-party
dependencies from the configured Python package index.

| Wheelhouse | Interpreter |
| --- | --- |
| Linux x86-64 | CPython 3.11 |
| macOS ARM64 | CPython 3.12 |

Extract the selected archive into a new directory, verify its SHA-256 against
the release checksums, and run these commands from that directory.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=pyscf pyscf==2.14.0
python -m pip install --find-links wheelhouse matrix-cli==0.1.0rc9
python -m pip check
matrix-keymaker --list-protocols
python -m matrix_core.protocol_library --verify-implementations --require-complete --output keymaker-audit.json
```

The Linux wheels are built on Oracle and use the Linux system libraries
available there. The macOS wheels are built on Apple silicon. The wheelhouse
lists the exact Python ABI, source revision and hashes of its wheels.

See [Scientific Data](../SCIENTIFIC_DATA.md) for archived inputs and
[the installation guide](../INSTALL_MATRIX.md) for external backends.
