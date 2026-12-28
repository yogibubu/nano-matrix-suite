# MATRIX release-candidate procedure

Release candidate 10 is the integrated freeze of the current MATRIX codebase.
It adds the complete capability-driven desktop surface for Keymaker and every
scientific tool, persistent workflow/job coordination, artifact dashboards,
the shared ZAFF force-field library with an explicit GFN-FF fallback, the
common LINK/SENTINEL large-system runtime policy, CHARM-based cyclic ZAFF
fields, scalable ORACLE perception and the general Gaussian ReadAllGIC/Gen
export contract.

Release candidate 4 freezes the scientific ownership graph and the
ARCHITECT–ZAFF runtime boundary. ORACLE stops at perception, canonical PIC/B
source and posterior geometry corrections; SMITH owns SONIC construction and
motion diagnostics; LINK owns optimization, scans and SENTINEL orchestration;
TRINITY owns vibrational analysis; ARCHITECT owns ZAFF construction and
`matrix-zaff` owns resident E, E+G and E+G+H execution.
The four ZAFF benchmarks now report fully numerical, exact-QM-term and
protected-QM-core/compressed-tail paths, diagonal PIC/local-SONIC baselines,
dominant chemically labelled couplings, 5/2/1% models and independent analytic
derivative validation.

Release candidate 3 added the standalone ORACLE distribution boundary: public
`matrix_oracle.analyze_structure`, `oracle` and `matrix oracle` commands,
portable TOML/environment configuration, bundled publication examples, JSON
provenance reports and clean-venv verification. `matrix-chem` remains the
single scientific implementation and is not copied into the user-facing
package.

Release candidate 2 adds publication-blocking ORACLE aromaticity regressions:
fused pyrene is recognized, whereas saturated cubane and thujone rings are not
promoted by strain-induced delocalization proxies.  Ferrocene eligibility
ignores metal--ring coordination contacts when counting the non-metal valence
environment.

The current integrated candidate is `0.1.0rc10`; a stable `0.1.0` is created
only after the consumer and clean-install gates below pass. All in-tree
components use the version in the root `VERSION` file and pin one another to
that exact value. The integrated tag freezes one coherent repository revision,
and the wheelhouse manifest records the verified component versions.

## Immutable source boundary

Record the exact Git commit used by SMITH, ORACLE, LINK, MORPHEUS and TRINITY.
Manuscripts and standalone packages must pin a commit or signed tag, never a
local checkout path or a moving branch name.

## Build a wheelhouse

The installer chooses both the checkout and output directories:

```bash
export MATRIX_HOME=/path/to/your/MATRIX
export MATRIX_WHEELHOUSE=/path/to/your/matrix-wheelhouse
source "$MATRIX_HOME/scripts/matrix_env.sh"
matrix-set
python "$MATRIX_HOME/tools/build/build_matrix_wheelhouse.py" "$MATRIX_WHEELHOUSE"
```

This clones nothing: all package wheels are built from the same local
checkout.  The root `pyproject.toml` is monorepo metadata and intentionally
does not produce an empty wheel.  The
generated `matrix-wheelhouse-manifest.json` uses
`matrix.wheelhouse.v2` and records the commit, synchronized MATRIX component
versions, Python ABI, operating system, architecture, SHA-256 and compiled
extensions present in each wheel. The builder refuses a non-empty destination,
missing/duplicate distributions and a native package that does not actually
contain its required extension. Coherence means that all 43 wheels come from
the same repository revision and carry the root `VERSION` value.

Produce a separate wheelhouse on every supported platform tuple. In
particular, ORACLE Linux and MAC-STUDIO ARM64 must build their native wheels
locally from the same source commit. Wheel manifests may be compared and
archived together, but compiled wheels and shared libraries must not be copied
from one architecture to the other. A successful compiler subprocess is not
enough: the v2 manifest and the clean-wheel native test gate must both confirm
that `matrix_chem._chem_native`, `matrix_mifune._mifune_native` and
`matrix_zaff._zaff_native` load from the installed wheel environment.

Install the candidate into a user-selected clean environment with:

```bash
export MATRIX_TEST_ENV=/path/to/your/matrix-test-venv
python3 -m venv "$MATRIX_TEST_ENV"
source "$MATRIX_TEST_ENV/bin/activate"
python -m pip install --upgrade pip
python -m pip install "$MATRIX_WHEELHOUSE"/*.whl
```

Third-party scientific and GUI dependencies are installed through
`matrix-set` or the declared workstation profile; the wheelhouse contains the
MATRIX code itself.

For the smaller ORACLE publication artifact, build and verify a separate
user-selected release directory:

```bash
export ORACLE_RELEASE=/path/to/oracle-release
python "$MATRIX_HOME/tools/build/build_oracle_release.py" "$ORACLE_RELEASE" --with-formats
python "$MATRIX_HOME/tools/audit/verify_oracle_install.py" "$ORACLE_RELEASE"
```

`oracle-release-manifest.json` pins the source revision and every artifact
checksum; `oracle-clean-install.json` records the out-of-tree smoke result.

## Release gates

1. Ruff correctness gate.
2. Full pytest suite on Python 3.11 and the supported workstation Python.
3. LINK-SENTINEL conformance cycle.
4. ORACLE orientation, finite-group and quasi-symmetry validation.
5. SMITH standalone examples and direct LINK/MORPHEUS consumption.
6. Clean architecture-local wheelhouse build with a v2 manifest containing all
   43 packages and every required native extension.
7. Green GitHub Actions check on the release commit.
8. Standalone ORACLE install and five-case publication smoke corpus.
9. Machine-readable tool-ownership and artifact-edge contract tests.
10. Passing ARCHITECT analytic E/G/H validation for glycine, phenol, uracil
    and cyclohexanol, plus the LINK–SENTINEL backend cycle.
11. Host qualification for every enabled execution node: capability snapshot,
    clean wheelhouse, isolated imports and architecture-specific native/reference
    numerical parity.

After these gates, merge the release PR, tag the merge commit, and update
manuscript pins only if the committed content changed.
