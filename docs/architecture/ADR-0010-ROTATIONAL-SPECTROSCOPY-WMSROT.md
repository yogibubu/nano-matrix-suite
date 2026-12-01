# ADR-0010: Rotational Spectroscopy And WMS-Rot

## Status

Superseded for full production calculations by ADR-0035. WMS-Rot remains the
reduced first-party rotational tool deployed on the web, as well as a
compatibility and regression target for LOCK.

## Context

WMS-Rot is available at <https://www.skies-village.it/webtools/wmsrot/> and
already implements rotational spectrum simulation, WMS-Prep, WMS-FitRot and
wavefunction post-processing workflows. The page is a browser application: it
loads Pyodide, Plotly and the WMS-Rot Python engine into the user's browser and
states that calculations are executed locally, without a remote calculation
server.

The Hamiltonian and fitting code were developed in the group. Rewriting that
work inside MATRIX would be wasteful and would create a second implementation
to validate. The architectural issue is not the WMS-Rot science code; it is the
boundary. MATRIX is organized around one enriched `xyzin` container, one
adapter for each external format, and scientific modules that can run
standalone when their required `xyzin` sections are present.

## Decision

MATRIX keeps two deliberately different delivery profiles. **WMS-Rot is the
reduced browser edition** for rapid rigid/semi-rigid rotational simulation,
basic distortion and fit workflows with no installation. **LOCK is the full
installed MATRIX engine** for LAM/DVR contraction, rovibronic, spin, hyperfine,
field, symmetry, fitting and compiled large-block workflows. WMS-Rot is kept in
these forms:

- a browser engine for the reduced web workflow;
- a vendored Python engine used by explicit LOCK/WMS-Rot regression comparisons;
- a first-party browser-suite snapshot for WMS-Rot/WMS-Prep/WMS-FitRot/
  WMS-Wavefunctions reference;
- an external browser reference;
- a compatibility target for generated input files;
- a numerical comparison source when future extensions are added.

MATRIX will not depend on the public WMS-Rot URL for production calculations.
The GUI may still open the WMS-Rot page, and `matrix rovib wmsrot-input`
exports a WMS-Rot input file from normalized `xyzin` sections.

The browser snapshot lives under `external/wmsrot-site/`. The callable Python
reference engine is copied to `matrix_rovib.vendor.wmsrot_engine` and is loaded
explicitly through `load_wmsrot_reference_engine`. Vendored browser JavaScript must not become a private
parser or data model for MATRIX; shared adapters still own Gaussian/QM parsing.

## Contract

The internal source of truth remains:

- `#ROTATIONAL` for rotor type, representation, point group, Watson reduction,
  rotational constants, temperature, dipole components and optional `Q_rot`.
  `AE_MHZ/BE_MHZ/CE_MHZ` identify equilibrium constants,
  `A0_MHZ/B0_MHZ/C0_MHZ` identify explicit ground-state constants, and
  `CONSTANT_KIND` plus `CONSTANT_SOURCE` make the active value and provenance
  unambiguous;
- `#DELTABVIB` for rovibrational corrections;
- `#ROTATIONAL_SPECTRUM` or equivalent workflow outputs for generated line
  lists, assignment tables and broadened/publication spectra.

The WMS-Rot bridge is an export adapter:

```bash
matrix rovib wmsrot-input molecule.xyzin --out molecule.wmsrot.txt
```

The native LOCK engine is the run backend:

```bash
matrix rovib rotational molecule.xyzin --out rotational.report
matrix lock rotor-spectrum molecule.xyzin --out molecule.rotational.csv \
  --plot molecule.rotational.svg --table molecule.rotational.tex
```

The adapter/backend must not parse Gaussian logs, infer topology, or duplicate
QM reader logic. Missing hyperfine constants or centrifugal distortion terms
are exported or passed as zeros until those data are represented in shared
MATRIX sections.

## Consequences

- The Rotational Spectroscopy window computes equilibrium constants from the
  normalized geometry, resolves ground-state corrections without applying
  `DeltaBVib` twice, runs the local WMS-Rot Hamiltonian, persists
  `#ROTATIONAL_SPECTRUM`, and exports CSV, SVG/PDF and LaTeX.
- Reproducible MATRIX calculations use copied first-party code inside
  `matrix-rovib`, not an external website call.
- New full-model extensions belong to LOCK. WMS-Rot receives only features
  compatible with its reduced browser profile and artifact bridge.

Hamiltonian terms shared by both profiles use the portable
`matrix.lock.operator_manifest.v1` contract. A manifest declares Hilbert
spaces, refinable parameters, primitive-matrix expressions, Hermitian
completion and molecular symmetry without executable source. WMS-Rot can
consume the `wms-rot` or `portable` profile in Pyodide; LOCK binds the same
manifest to rotational, DVR/LAM, spin or coupled-F primitive registries and
uses its dense, matrix-free or compiled executor. Every compilation can emit a
`matrix.lock.operator_manifest_audit.v1` record with a content hash,
dimensions, term sparsity and numerical Hermiticity defects.

## Follow-up TODO

- Replace WMS-Rot `pandas.DataFrame` boundaries with MATRIX typed line-list and
  assignment records backed by NumPy arrays where appropriate. Keep `pandas` as
  a compatibility dependency until the output, filtering and CSV behavior has
  golden-test coverage against the imported WMS-Rot engine.
- Homologate WMS-Rot further to MATRIX conventions: shared xyzin sections,
  shared run manifests, shared diagonalizer, shared publication-export backend,
  and no private Gaussian/QM/topology parsing inside the rotational tool.
- Keep the vendored WMS-Rot Hamiltonian as a frozen comparison source.
