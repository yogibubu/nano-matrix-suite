# MATRIX Desktop architecture

## Goal

MATRIX Desktop is a thin PySide6 shell that follows the shared workflow
separation. It presents one shared project and independent tool
windows without moving scientific logic into widgets.

## Package boundaries

- `matrix-gui`: desktop shell, declarative tool registry, project state, job
  runner, logs and manifests;
- scientific packages: typed requests/results, parsers and algorithms;
- `matrix-core`: workspace, sectioned xyzin, checksums and run manifests;
- `matrix-oracle`: ORACLE scientific services and thin presentation controllers,
  not the owner of the MATRIX shell.

Qt is optional. Importing `matrix_gui`, its registry, project model or job
runner must work without PySide6. Qt imports occur only when the application is
actually launched.

## Window model

The registry contains nine canonical windows:

1. ORACLE;
2. SMITH;
3. ARCHITECT;
4. LINK;
5. MORPHEUS;
6. TRINITY;
7. rotational spectroscopy;
8. vibrational spectroscopy;
9. thermochemistry/state counting.

Each window declares required, optional, owned and compatibility sections. The
shell derives readiness from the open `xyzin`; it does not reproduce scientific
validation.

## Tool windows

| Window | Consumes | Actions exposed by the desktop |
| --- | --- | --- |
| ORACLE | source geometry or existing `xyzin` | import and continuous perception, validation, topology report, synthons, atom classes and canonical PIC/B source |
| ARCHITECT | frozen ORACLE/SMITH state; L0+L1, L1+L2 or L0+L1+L2 derivatives and scans | dedicated window for ZAFF PIC/local-SONIC/hybrid construction, exact/hybrid/refitted coupling policies, weighted PES/residual and multi-component property surfaces, joint SVD diagnostics and force-field inspection |
| SMITH | `SYMMETRY`, `TOPOLOGY`, `SYNTHONS`, optional fragments and Hessian | SONIC/SYCART build, symmetry and pseudo-bond policy, human-readable coordinate diagnostics, shared SONIC/normal-mode motion viewer, Gaussian 16-compatible export |
| LINK | frozen `GIC`, optional active-variable JSON | QM-backed Cartesian/SONIC optimization with optional CV exponential E/G/H; deterministic SENTINEL mock for 1D/2D scans, partial spaces, batches and restart |
| MORPHEUS | `ISOTOPOLOGUES`, optionally `GIC` | semiexperimental fit, robust loss, fixed-coordinate and validation controls |
| TRINITY | `GIC` plus Cartesian Hessian, or `QFF` | harmonic GF/PED and scaling; VPT2/VCI |

These forms construct command/service requests only. Scientific parsing,
projection, fitting, GF solution and electronic evaluation remain in their
own packages. LINK realizes and evaluates requested points; SENTINEL owns their
selection.

The ARCHITECT logo combines a drafting compass with a molecular graph on a
blueprint and four concentric ZAFF zoom levels. It uses the common MATRIX navy,
teal, gold and warm-white palette and is distributed as both the reproducible
SVG source and the 512-pixel PNG consumed by Qt.

### SMITH motions tab

The SMITH window separates coordinate construction, motion inspection and
Gaussian export. `matrix_gui.owner_engines.motion_data` adapts the scientific services to one
immutable molecular-motion model; `matrix_gui.motion_viewer` only renders and
animates that model. SONIC trajectories come from the versioned
`matrix.smith.sonic_diagnostics.v2` manifest, while the loader retains v1
compatibility. The viewer filters by family, local domain/pseudogroup and
global/local total-symmetry character. Mass-weighted SONIC display directions
carry explicit average, isotope, Hessian or isotopologue provenance. Normal modes come from the
translation/rotation-projected mass-weighted Cartesian Hessian, either directly
from `#CARTESIAN_HESSIAN` or after stationary-point transformation of a frozen
SONIC Hessian with its B matrix. Qt does not perform the diagonalization.

### ORACLE-to-ARCHITECT hand-off

The ORACLE **L1 → PL1 / ARCHITECT hand-off** tab keeps the ownership boundary
visible. Its first action calls `matrix oracle refine-l1`, always writes a new
project, and exposes the CV posterior, BL1 conjugation, calibrated PL1
O--H···O(H) term, locality threshold and back-transformation controls. The
second calls `matrix_architect.cli build`; it is enabled only when
`#CARTESIAN_HESSIAN` is present. Hessian reduction, non-bonded subtraction,
coupling selection and ZAFF serialization are exposed only in ARCHITECT. No
scientific equation or Hessian projection is implemented in Qt.

### LINK core--valence control

The LINK optimizer checkbox maps to `--core-valence-exponential` and then to
`OptimizerSettings.include_cv_exponential_field`. When selected, LINK adds the
ORACLE exponential pair energy and its analytic gradient/Hessian after every QM
backend evaluation. The control explicitly states that this potential is not
ORACLE's a posteriori geometry transformer.

## Project and execution model

Opening an `xyzin` creates or reuses a sibling `<name>.matrix` workspace with:

```text
inputs/  runs/  outputs/  reports/  cache/  logs/
```

GUI jobs execute asynchronously through `MatrixJobRunner`. Each job receives a
tuple of process arguments, never a shell command string, and writes:

- an isolated run directory;
- `job.log` with merged standard output/error;
- `manifest.json` using the shared MATRIX manifest builder;
- input and output checksums when files exist.

The private `{gui_job_dir}` token is resolved by the runner after allocating an
isolated job directory. Tool windows therefore do not manufacture competing
run-directory names. A completed job causes the shell to reopen the same
`xyzin` and broadcast the new immutable `MatrixProjectState` to every open
window.

## Maintenance rules

1. Add a non-Qt service contract before building a scientific form.
2. Keep GUI controllers thin and route operations through their canonical owner.
3. Do not duplicate parsers, Gaussian writers or backend launch logic.
4. Keep the complete suite green after every change.
