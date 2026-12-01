# nano-Matrix Package Architecture

nano-Matrix is organized as narrow packages with explicit data contracts. KEYMAKER
orchestrates these packages; it must not duplicate scientific logic.

Every package and execution backend is governed by the suite-wide
[`nano-Matrix scientific contract`](NANO_MATRIX_SCIENTIFIC_CONTRACT.md):
physical models are continuous, asymptotically correct and free of topological
discontinuities, and every scientific operation has one canonical owner.

The scientific ownership chain is:

```text
ORACLE import/perception/PIC source -> SMITH builds SONIC
                                     -> ARCHITECT builds ZAFF
                                     -> ZAFF executes compiled fields
                                     -> SERAPH prepares finite solid interfaces
                                     -> SENTINEL selects PES points
                                     -> LINK/TRINITY/MORPHEUS consume
```

ORACLE here means the perception layer that owns topology, symmetry, atom
equivalence, synthons, redundant primitive coordinates and their Wilson B
matrix. KEYMAKER exposes ORACLE as one tool window.
SMITH is the tool that constructs SONIC coordinates. SENTINEL selects PES
points with sequential, genetic or Monte Carlo strategies. TRINITY is the
SONIC-consuming vibrational umbrella; its implemented modules are split across
`matrix_gf`, `matrix_dvr` and `matrix_vpt2_vci`. LINK is the parallel
electronic-structure layer for minimum/TS optimization, Cartesian realization
and E/G/H evaluation.

## Package Boundaries

- `matrix_core`: dependency-light infrastructure only: version, environment,
  paths, manifests, provenance, workspace handling, sectioned-container
  utilities, workflow/tool contracts and common validation/errors. It owns no
  chemistry, QM data, force-field parameters or NumPy/SciPy numerical kernels,
  and contains neither the suite parser nor scientific-tool dispatcher
  imports. Atomic handoff, verified transfer, tool compatibility and unit
  coherence are explicit public contracts used by Keymaker; the complete
  package-local Pyflakes gate prevents facade drift.
- `matrix_numerics`: shared numerical kernels and runtime compute-backend
  selection. It owns dense Hermitian diagonalization and the validated
  CPU/GPU/neural-inference policy used by scientific packages.
- `matrix_cli`: installed suite-level command aggregation and the `matrix`,
  `link` and `smith` entry points. It is intentionally the top layer that may
  dispatch to every scientific package; lower packages never depend on it.
  Parser and command families live in `matrix_cli.parsers` and
  `matrix_cli.commands`, source-checkout discovery in `matrix_cli.bootstrap`,
  and the thin execution dispatcher in `matrix_cli.cli`.
- `matrix_link`: legacy package name for external-source import and
  normalization into enriched `xyzin` state. It is the entry gate and may invoke
  ORACLE perception during preprocessing, but it does not own topology semantics
  and is not the scientific LINK module.
- `matrix_chem`: ORACLE perception and primitive-source kernel: geometry,
  topology, rings, symmetry, atom equivalence, bond orders, synthons, redundant
  primitive definitions/B matrices and accuracy-ladder-aware refinement layers.
  It also owns geometry alignment, isotopologue records and enriched-XYZ
  geometry parsing. Its public facade explicitly carries the collective-variable,
  noncovalent-manifest, structural-correction and primitive-coupling contracts
  consumed by MIFUNE, SENTINEL and ARCHITECT; a complete package-local Pyflakes
  gate protects that boundary.
- `matrix_smith`: SMITH/SONIC definition and SONIC B-matrix evaluation. It
  consumes ORACLE's primitive/B contract and owns special/composite coordinate
  families, rank reduction, optional symmetry adaptation, frozen GIC schemas
  and Gaussian-readable coordinate exports. The package name remains
  `matrix_smith` for compatibility. Frozen data models and topology-section
  readers and analytic primitive/B-matrix kernels are separated from the
  coordinate-definition orchestrator in `models.py`, `topology_io.py` and
  `numerics.py`. Primitive generation, rank reduction/symmetry adaptation,
  coordinate/B-matrix evaluation and Gaussian export are independently owned
  by `primitive_generation.py`, `symmetrization.py`, `evaluation.py` and
  `gaussian_export.py`; `definition.py` coordinates these services and
  serializes the frozen result. Its public facade is a unique, fully resolvable
  contract, including the SALC path-diagnostics API, and its package-local Ruff
  profile enables the complete Pyflakes rule family so extracted-module
  residue cannot silently accumulate again.
- `matrix_gf`: TRINITY harmonic Cartesian-Hessian to internal-coordinate
  GF/PED and curvature-improvement module. It
  owns `HessianInput`, Wilson GF linear algebra, frozen-GIC Hessian
  transformation, Pulay scaling, large-amplitude classification and report/CSV
  services. A complete package-local Pyflakes gate protects the split between
  multilevel coordination and the internal-coordinate scaling kernel.
- `matrix_qm`: shared enriched-XYZ contracts for Cartesian Hessians, normal
  modes and QFF/anharmonic force fields, plus backend capability/basis
  registries and their schemas. The backend-neutral linear and property-surface
  fitting contracts consumed by ARCHITECT and TRINITY are explicit public
  exports; a complete package-local Pyflakes gate protects this shared layer
  independently of which external QM adapters are installed on a host.
- `matrix_rovib`: rotational and rovibrational contracts plus the
  MATRIX-adapted vendored WMS-Rot Hamiltonian engine. The vendored engine
  remains the physical source of truth; its package-local complete Pyflakes
  gate removes inert Python state without changing Hamiltonian, intensity or
  hyperfine formulas.
- `matrix_vpt2_vci`: TRINITY anharmonic normal-mode VPT2/VCI module. It owns QFF data,
  normal-mode basis selection, VPT2, VCI and Davidson diagonalization. It does
  not build or evaluate GICs.
- `matrix_dvr`: TRINITY scan/grid to DVR levels and wavefunctions, including
  puckering-path backends.
- `matrix_mifune`: molecular dynamics, Langevin, rigid-body and variable-cell
  NPT execution. It owns reversible multiple-time-step integration, restart
  state, GPU exact-minus-surrogate acceleration, the optional Apple Neural
  Engine surrogate and architecture-local native rigid-body kernels. Its
  public facade is unique and resolvable, and its package-local complete
  Pyflakes gate covers every Python fallback and hardware dispatch path.
  Keymaker exposes NVE, NVT and rigid variable-cell NPT through the same
  scientific-owner bridge. NPT requires fixed intramolecular bodies and an
  explicit spherical or ellipsoidal NPBC contract; every accepted cell change
  rebuilds and re-acknowledges the active LINK/ZAFF evaluator before it can be
  used.
- `matrix_sentinel`: sequential, genetic and Monte Carlo PES point-selection
  strategies.  It owns scan order, populations, Markov chains, RNG state and
  sampling termination, but never owns SONIC-to-Cartesian realization or
  E/G/H. Its public facade is unique and resolvable, and a package-local
  complete Pyflakes gate protects random-walk, MALA, delayed-acceptance,
  replica-exchange and Wang--Landau state transitions.
- `matrix_seraph`: finite solid-surface/interface geometry preparation. It
  cuts the explicit surface, proposes adsorption/diffusion geometries and
  freezes their handoff to ZAFF/LINK/SENTINEL/CYPHER. Solvent cavities and
  density compensation belong to ARCHITECT, equilibration to SENTINEL MC or
  MIFUNE MD, and density-field freeze to ZAFF. Legacy growth, stochastic,
  carving, hybrid and mixture APIs remain importable for compatibility but
  are not selected by new KEYMAKER workflows. The complete package-local
  Pyflakes gate covers both legacy construction and finite-surface handoffs.
- `matrix_link`: owns the physical point-evaluation and minimum/TS optimizer
  implementation, including overlap-tracked eigenvector following, exact final
  Hessian/frequency validation and bidirectional IRC verification. Direct
  rigid/soft back-transformation, the evaluation service and engine-Hessian
  normalization are explicit public contracts, protected with a complete
  package-local Pyflakes gate.
- `matrix_trinity`: TRINITY vibrational/anharmonic facade. TRINITY constructs
  and consumes molecular harmonic/anharmonic fields, either from
  direct QM derivatives or by sampling an ARCHITECT/ZAFF field. The persistent
  `CurvilinearDeltaBVibJob` and the method-selectable
  `MethodAwareCurvilinearDeltaBVibJob` have distinct facade names; a complete
  package-local Pyflakes gate prevents either from silently shadowing the
  other.
- `matrix_architect`: ZAFF force-field constructor. It consumes the frozen
  ORACLE primitive/synthon source and optional SMITH local-SONIC definition,
  compares PIC and local-SONIC models at equal error, selects and interprets
  couplings, and writes immutable versioned field artifacts. It never owns
  ORACLE perception, SMITH coordinates or production E/G/H execution.
  Historical nonbonded imports remain explicit compatibility aliases to the
  resident ZAFF kernels; the complete package-local Pyflakes gate keeps those
  aliases distinct from ARCHITECT-owned construction code.
- `matrix_zaff`: resident ZAFF potential backend. It loads compiled fields
  without invoking ARCHITECT and exposes distinct analytic energy-only, E+G
  and E+G+H paths through the common potential contract. It owns runtime
  coordinate execution, B-prime transformations, bonded/non-bonded kernels,
  persistent pair-list/FMM state, charge response, polarization, confinement
  and CPCM. Runtime consumers depend on ZAFF, never on ARCHITECT. Its complete
  package-local Pyflakes gate covers the resident runtime without reaching
  into ARCHITECT construction or MC/MD orchestration.
- `matrix_morpheus`: semiexperimental geometry refinement. Its default model
  consumes SMITH/SONIC frozen GIC definitions and B matrices, then performs
  least-squares refinement and uncertainty propagation. Its optional
  symmetry-Cartesian model builds a Hessian-free translation/rotation-free
  Cartesian displacement basis, filters totally symmetric directions and
  propagates final errors to primitive internal coordinates without using a GIC
  B matrix. Immutable result/request-side fit records live in `models.py`;
  Gaussian-style constraint parsing/projection lives in `constraints.py`; and
  trust-region and Levenberg--Marquardt linear algebra lives in `solver.py`.
  SONIC model construction and coordinate constraints live in
  `coordinate_model.py`, observable/Jacobian/covariance and iteration kernels
  in `measurement_model.py`, and reporting, diagnostics and serialization in
  `fit_outputs.py`. The reduced `fit.py` orchestrates the two refinement paths
  and their checkpoints. Its package-local Ruff profile enables the complete
  Pyflakes rule family. The public facade has one canonical cache-or-calculate
  TRINITY handoff from `trinity_deltabvib`; the older batch-oriented variant
  remains explicitly accessible from `integrated_workflow`.
- `matrix_gaussian`: Gaussian input/output adapters. Gaussian is a file-format
  source, not a solver dependency. Its ROVIB compatibility surface explicitly
  declares the semidiagonal-cubic helpers re-exported by the package facade,
  and a package-local complete Pyflakes gate protects that boundary.
- `matrix_engines`: active executable/source discovery and build checks for
  Fortran kernels.
- `matrix_gui`: suite-level PySide6 shell, declarative tool registry, project
  state, asynchronous job runner, logs and manifests. Its headless contracts
  do not depend on Qt. Its public facade explicitly includes the production
  controls and Keymaker ring-reconstruction workflow used by Keymaker, and a
  package-local complete Pyflakes gate keeps orchestration-module boundaries
  auditable.
- `matrix_oracle`: ORACLE-specific and legacy GUI compatibility controllers.
  The old monolithic dashboard remains callable while windows migrate to
  `matrix_gui`; no new suite-level workflow should be added there. Its eager
  facade exports are literal and its optional controllers are appended once
  through the lazy-export registry, so `__all__` is unique and statically
  auditable. The package-local Ruff profile enables all Pyflakes rules.

## Repository invariants

- Every scientific tool satisfies
  `docs/architecture/NANO_MATRIX_SCIENTIFIC_CONTRACT.md`; discrete topology
  and neighbour structures may accelerate or report a calculation but may not
  introduce discontinuities into a physical model.
- The root `VERSION` file is the sole release-version source. Every package
  version and every internal exact pin must match it; use
  `tools/maintenance/sync_matrix_versions.py --check` in read-only validation and
  `--write` only for an intentional release transition.
- Required internal dependencies must form an acyclic graph. Optional backend
  and integration imports must also be declared in an appropriate extra.
  `tools/matrix_dependency_baseline.json` records a zero-undeclared-edge
  baseline, so CI rejects any new hidden dependency.
- Every package must import in a subprocess exposing only its declared
  required MATRIX dependency closure. This prevents a developer checkout from
  hiding missing `pyproject.toml` requirements.
- `matrix-cli` is the installed suite aggregator and directly pins every other
  in-tree distribution. It must not obtain a component accidentally through a
  transitive GUI or scientific-package dependency.
- The modular `matrix-cli` parser and dispatcher tree enables Ruff `F401` in
  its package-local configuration. Command-family extraction must not leave
  stale imports in the installed orchestration layer.
- The source-tree packages `matrix`, `matrix_oracle`, `oracle` and
  `oracle_gui` are forbidden. Invocation is through installed entry points;
  the development fallback is the explicit `tools/matrix_run.py` launcher.

## GIC Data Flow

```text
Cartesian reference geometry + ORACLE #PRIMITIVES
  -> matrix_smith.define_gics_from_cartesian(symmetrize=True|False)
  -> oracle.gic.definition.v1
       primitives, U matrix, labels, names, irreps, point group, symmetrized flag

Current Cartesian geometry
  -> matrix_smith.evaluate_gic_definition(schema, geometry)
  -> values, primitive B, GIC B, labels, names, irreps, point group
```

Symmetrization is an option of the definition stage only. Downstream programs
must consume the frozen labels and irreps; they must not re-symmetrize.

## TRINITY GF Flow

```text
Hessian adapter
  -> matrix_gf.HessianInput
Frozen GIC definition + current geometry
  -> matrix_smith.evaluate_gic_definition
HessianInput + B(GIC)
  -> matrix_gf internal Hessian/G matrix
  -> optional Pulay scaling
  -> Wilson GF, frequencies, normal modes, PED
```

`matrix_gf` is physically separate from `matrix_vpt2_vci` so additional
harmonic analyses can be added without touching VPT2/VCI, but both are
TRINITY modules and consume the same normalized force-field state.

## TRINITY VPT2/VCI Flow

```text
QFF adapter or normalized QFF text
  -> matrix_vpt2_vci.QuarticForceField
  -> active-mode selection/pruning/symmetry blocks
  -> VPT2 and/or VCI
  -> Davidson for large VCI spaces
```

VPT2/VCI works in Cartesian normal modes. It is intentionally independent from
GIC definition and B-matrix evaluation.

## TRINITY DVR and PES Flow

```text
SONIC large-amplitude coordinate/block
  -> matrix_gf classifies and exports F_SS, G_SS and G^{-1}_SS diagnostics
  -> matrix_dvr consumes scan/grid data and DVR boundary conditions
  -> levels, wavefunctions and large-amplitude diagnostics
```

For multidimensional vibrational-field fitting, TRINITY consumes the same SONIC
coordinate identities and ORACLE topology/symmetry metadata, fits analytic or
grid-backed molecular fields, and exports QFF/property data to its VPT2/VCI and
DVR branches. SENTINEL owns acquisition-point selection and LINK realizes and
evaluates those points. ARCHITECT/ZAFF may replace direct QM as the E/G/H source
without taking ownership of the resulting TRINITY field.

SENTINEL owns external scan order used to acquire local derivatives. A scan
direction can be a frozen SONIC coordinate, a stored Cartesian normal mode or
an explicit Cartesian vector. LINK returns normalized point records with
energy, gradient and optional Hessian values, so GF curvature acquisition,
geometry optimization, DVR and TRINITY field fitting can share the same
finite-difference service.

## SEfit Flow

Default GIC model:

```text
Cartesian parent geometry
  -> matrix_smith.define_gics_from_cartesian(symmetrize=True)
  -> GICForge post-pruning GICSYM schema/manifest
  -> totally symmetric frozen GIC subspace
  -> analytic B / Cartesian projector as needed
  -> semiexperimental least-squares refinement
  -> Cartesian rSE_e + primitive internal coordinates/errors
```

Optional symmetry-Cartesian model:

```text
Cartesian parent geometry
  -> GICForge SYCART symmetrized Cartesian coordinates
  -> translations/rotations projected out
  -> Cartesian displacement basis with assigned irreps
  -> totally symmetric symmetry-Cartesian subspace
  -> semiexperimental least-squares refinement in Cartesian amplitudes
  -> Cartesian rSE_e + primitive internal coordinates/errors
```

The two SEfit coordinate models share observations, correction conventions,
parameter classes, primitive constraints, covariance analysis and reporting.
Only the working-coordinate basis and Cartesian update map differ.
Neither model regenerates coordinates inside SEfit: both call the public
GICForge API and consume the frozen post-pruning schema or SYCART coordinates.

Reusable SEfit submodules:

- `matrix_morpheus.constraints`: public Gaussian-style constraint parsing,
  expression values/targets and analytic-vs-finite-difference B-matrix checks.
- `matrix_morpheus.diagnostics`: public SVD, uncertainty and iteration-trace
  CSV helpers.
- `matrix_morpheus.performance`: cached isotope-aware mass vectors used by
  observable and Jacobian builders.
