# nano-MATRIX

**Molecular Analysis Toolkit for Reusable Integrated eXperiments**

nano-MATRIX is the public name of the complete project. The established
`matrix-*` package names, Python imports, schemas, command names, and the
MATRIX acronym remain stable compatibility contracts.

nano-MATRIX is an integrated molecular-analysis suite with explicit scientific
ownership. ORACLE owns topology, primitive coordinates and their Wilson B matrix;
SMITH for ESALC construction from that primitive source; LINK for every
internal-to-Cartesian realization, minimum/TS optimization and E/G/H evaluation;
SENTINEL for sequential, genetic and Monte Carlo PES point selection;
ARCHITECT for authoring and compiling transferable fields; ZAFF for their
resident E, E+G and E+G+H execution; TRINITY
for construction and use of molecular anharmonic fields; and MORPHEUS for
semiexperimental refinement. SENTINEL proposes points in active-variable space
and never consumes B. The
MATRIX desktop is entered through **Keymaker**, a conversational avatar that
asks what the researcher wants to achieve, creates a named auditable project
folder and guides the work from chemical question to experimental decision.
The scientific tools remain separate internal windows selected as the guided
project requires. Stable service, CLI and manifest contracts separate the
scientific packages.

## Install on Apple Silicon from the public release

The [macOS packaging release](https://github.com/yogibubu/nano-matrix-suite/releases/tag/0.1.0rc9-macos.1)
provides prebuilt wheels for macOS arm64 and CPython 3.12. Use a fresh virtual
environment. The installation requires internet access for third-party wheels
and uses the standard Python package index.

```sh
base_url=https://github.com/yogibubu/nano-matrix-suite/releases/download/0.1.0rc9-macos.1
archive=nano-MATRIX-0.1.0rc9-macos-arm64-cp312-wheelhouse.tar.gz
curl -fLO "$base_url/$archive"
curl -fLO "$base_url/SHA256SUMS.txt"
shasum -a 256 -c SHA256SUMS.txt
mkdir nano-matrix-wheelhouse
tar -xzf "$archive" -C nano-matrix-wheelhouse
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: pyscf==2.14.0
python -m pip install --only-binary=:all: --find-links nano-matrix-wheelhouse matrix-cli==0.1.0rc9
python -m pip check
matrix --help
```

## Install from source

Use Python 3.11–3.13 and a C++17 toolchain. Build and install the suite from
this checkout.

On macOS, install the Xcode Command Line Tools or Xcode. The wheelhouse
builder uses Apple Clang and the macOS SDK, including when Python comes
from a Conda environment.

```sh
git clone https://github.com/yogibubu/nano-matrix-suite.git
cd nano-matrix-suite
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=pyscf pyscf==2.14.0
python tools/build/build_matrix_wheelhouse.py wheelhouse
python -m pip install --find-links wheelhouse matrix-cli==0.1.0rc9
python -m pip check
matrix --help
```

The standard install includes [NEO](packages/matrix-neo/README.md) with its
three xTB weights. To request the geometry correction, use
`matrix link optimize` with `--backend matrix-gfn2`, `--method MATRIX-GFN2`
and `--geometry-correction`. See the [installation guide](docs/INSTALL_MATRIX.md)
for desktop setup and external backends.

[Release notes](docs/releases/NANO_MATRIX_0.1.0rc9.md) describe the public
packages and verification. [Scientific data and checksums](docs/SCIENTIFIC_DATA.md)
describes the archived inputs. A normal installation uses the bundled fixtures.

The [release replay examples](examples/released_replays/README.md) reproduce
formaldehyde rovibrational absorption and water photoelectron lines from
archived inputs using the installed packages.

## Initial Scope

The integrated suite contains 43 version-synchronized component packages, plus three research packages (46 source packages in total).

- `matrix-core`: workspace layout, configuration, manifests, checksums and
  common errors.
- `matrix-numerics`: shared numerical kernels, native-backend selection and
  architecture-aware diagonalization used across the suite.
- `matrix-switch`: normalized molecular-input routing and source conversion
  before ORACLE perception.
- `matrix-chem`: ORACLE perception and redundant-coordinate kernel: atoms, masses, geometry,
  topology, rings, symmetry, continuous descriptors and synthons. It owns the
  canonical `MolecularGeometry` model and plain/enriched XYZ parsers.
- `matrix-smith`: SMITH/ESALC coordinate construction from ORACLE's redundant
  primitive/Wilson-B source, frozen schemas, SYCART and transformed ESALC
  B-matrix evaluation. It neither performs finite internal-to-Cartesian
  realization nor constructs B-prime. `matrix-smith` is the canonical package and no earlier coordinate-tool
  namespace is exported. ESALC is the public name; existing `sonic_*` Python
  symbols, lowercase CLI values and `matrix.*.sonic_*.v1` schemas remain
  readable as versioned compatibility identifiers.
- `matrix-morpheus`: semiexperimental geometry refinement, constraints,
  predicates, parameter classes, diagnostics and ensemble refinement. Its
  integrated microwave workflow fits a preliminary R0 structure immediately,
  while a single inexpensive L0 anharmonic force field is being calculated,
  then consumes isotope-specific DeltaBvib before the final fit against an
  independent PL1/PL2/L2 structural reference. Complete corrections already
  stored in XYZin are used directly; otherwise MORPHEUS asks TRINITY to compute
  only the missing isotopologues and caches them in the same XYZin. TRINITY,
  not MORPHEUS, owns the derivative acquisition, isotope-specific modes and
  vibration--rotation calculation. The
  Cartesian channel is retained for intensities and as an independent
  representation check. The final report compares input, R0 and
  semiexperimental equilibrium structures on common PICs (with uncertainties
  for both fits) and reports Kraitchman Rs substitution coordinates separately.
- `matrix-gf`: TRINITY harmonic/GF analysis, curvature improvement and
  large-amplitude classification in SMITH-generated ESALC coordinates.
- `matrix-qm`: the canonical Cartesian-Hessian contract and multi-engine
  dispatcher shared by GF and LINK/TRINITY, plus enriched-XYZ sections for
  Hessians, normal modes, QFF/anharmonic force fields, semidiagonal cubic force
  fields, electronic data and normalized QM properties. Native Gaussian,
  ORCA, Molpro, MRCC, CFOUR, xTB and PySCF readers all produce this one
  validated hartree/bohr-squared representation.
- `matrix-composite`: backend-independent orchestration of composite
  electronic-structure methods and their versioned calculation plans.
- `matrix-apoc`: APOC electronic analysis and state continuity. It converts a
  QM density matrix or complete molecular orbitals into `#QM_POPULATION`, and
  stores the AO metric, orbitals, occupations, densities and TD transition
  densities in a native TREXIO state. It builds natural orbitals,
  recanonicalizes equal-occupation spaces without changing the density and
  follows TD roots by transition-density overlap rather than energy order.
  ARCHITECT can invoke it directly before constructing ZAFF.
- `matrix-gaussian`: Gaussian input/output adapters, job status/run helpers,
  FCHK/QFF promotion, semidiagonal `freq=vibrot`/`freq=(numer,readharm,vibrot)`
  input generation and Gaussian log rovibrational promotion. Full
  `Freq=Anharm` parent fields are converted through the published full-3N
  normal/Cartesian transformation; isotope-specific Eckart projections use an
  adaptive sparse CPU/GPU service without repeating numerical Hessians.
- `matrix-et`: eT input/output and execution adapter implementing the shared
  MATRIX QM result contract.
- `matrix-molpro`: Molpro launch helpers and output adapters returning shared
  MATRIX geometry, Cartesian Hessians and enriched XYZ state.
- `matrix-orca`: ORCA launch/status helpers and output adapters for final
  geometry plus Cartesian Hessian data when printed by ORCA.
- `matrix-cfour`: CFOUR adapters for `FCMFINAL`/`GRD` Cartesian Hessian data.
- `matrix-turbomole`: TURBOMOLE control generation and point-result adapters
  used by LINK and Keymaker backend selection.
- `matrix-mrcc`: MRCC output adapters returning shared MATRIX geometry and
  enriched XYZ state.
- `matrix-gfn2`: the autonomous in-process MATRIX-GFN2 implementation used for
  semiempirical energies, gradients, populations and optimization support.
- `matrix-xtb`: native xTB launch/status and result parsers retained for
  explicit external reference calculations; libxtb/GFN-FF is a parity oracle.
- `matrix-architect`: the sole construction boundary for complete internal
  GFN-FF and ZAFF models. It consumes certified ORACLE topology and emits an
  immutable artifact that LINK evaluates through the resident registry.
- `matrix-pyscf`: PySCF script launcher and structured MATRIX result parser for
  reproducible energy, gradient, analytic Hessian and frequency calculations.
- `matrix-link`: LINK's internal-to-Cartesian realization services, including
  constrained pseudoinverse, finite torsional/fragment predictors and
  predictor--corrector continuation. Its NWChem adapter is selected by
  Keymaker like the other electronic-structure backends, carries the exact
  processor/thread/memory envelope into a structured launcher and reuses only
  the restart state belonging to the last accepted optimizer point. Legacy
  import/database adapters remain available temporarily in the same package.
  The package also owns the spherical and analytic ellipsoidal CPCM/ASC
  operators, their analytic gradient/Hessian assembly, and the Keymaker
  contract used by the non-dynamical ellipsoidal workflow.
- `matrix-neo`: pretrained molecular geometry refinement, with opt-in correction in LINK.
- `matrix-geomlearn`: historical synthon-based geometry-correction learning over canonical
  MATRIX molecular and provenance contracts.
- `matrix-sentinel`: restartable sequential scan, genetic and Metropolis Monte
  Carlo point-selection strategies over the frozen LINK--SENTINEL v1 contract.
- `matrix-mifune`: MIFUNE (Molecular Integrator for Flexible and Unified
  Nuclear Ensembles), the analytic-gradient molecular-dynamics layer. It
  provides reversible Cartesian and quaternion rigid-body propagation,
  SHAKE/RATTLE constraints, BAOAB Langevin and symmetric CSVR NVT sampling,
  exact restart state and parallel independent trajectories while reusing
  persistent evaluator-owned FMM and pair-list state. MIFUNE is independent of
  SENTINEL and any specific
  force-field or QM backend so that it can later acquire rigorously validated
  nonadiabatic states and propagators without changing the Monte Carlo layer.
- `matrix-seraph`: finite and periodic solvent-environment construction,
  mixture specifications and reproducible solvation campaign support.
- `matrix-sparks`: independent spectral-continuum solvers, photoelectron and
  vibronic response workflows, and batch electronic-grid services. SPARKS
  keeps its continuum execution and reference data behind an explicit package
  boundary so the standalone tools can be qualified independently.
- `matrix-rama`: reaction hypotheses and sampler-neutral reaction-path
  ensembles, reusing SMITH, SENTINEL, LINK and CYPHER rather than duplicating
  their coordinate, search, evaluation or clustering implementations.
- `matrix-cypher`: shared k-d-tree trajectory analysis and scalable,
  partition-aware phase-space ensemble reduction for every MATRIX tool.
- `matrix-niobe`: generic numerical inspection, projection, diagnostics and
  report generation over versioned MATRIX artifacts. It remains independent
  of scientific owner packages and keeps plotting dependencies optional.
- `matrix-fragments`: topology-backed fragmentation, fragment-library search
  and future assembly contracts.
- `matrix-fragment-ndo`: fragment NDO perturbation models with analytic local
  blocks.
- `matrix-rovib`: LOCK rotational and rovibrational spectra, including DVR
  large-amplitude motion coupled to overall rotation. See the
  [LOCK user guide](docs/manuals/LOCK_USER_GUIDE.md).
- `matrix-thermo`: thermochemistry from enriched XYZ state.
- `matrix-kinetics`: unimolecular canonical TST and microcanonical RRKM from
  normalized reactant/transition-state DOS, with network-ready manifests.
- `matrix-trinity`: TRINITY molecular harmonic and anharmonic-field facade;
  `matrix-link` independently owns optimization and Cartesian realization.
  TRINITY constructs QFFs from direct QM/E/G data or, alternatively, from an
  ARCHITECT/ZAFF field. It owns the mass-independent nonredundant internal
  F2/F3 field and rebuilds the GF modes, Eckart/principal-axis kinematics,
  mode-resolved vibration--rotation constants and DeltaBvib separately for
  every isotopologue.
- `matrix-engines`: Fortran and vendored backend discovery/build wrappers.
- `matrix-dvr`: TRINITY scan/grid to DVR workflows.
- `matrix-vpt2-vci`: TRINITY QFF, VPT2/VCI and Davidson workflows.
- `matrix-pdvci`: perturbatively dressed selected vibrational configuration
  interaction.
- `matrix-gui`: nano-Matrix desktop shell, project state, tool registry, asynchronous
  jobs, logs and manifests. Dedicated windows cover ORACLE, APOC, FRAGMENTS,
  SMITH, ARCHITECT (including the shared ZAFF library), LINK, SENTINEL,
  MORPHEUS, TRINITY and the spectroscopy/thermochemistry views. It contains no
  scientific algorithms.
- `matrix-cli`: the suite-level command dispatcher and non-GUI entry point for
  the same service and workflow contracts exposed through Keymaker.
- `matrix-oracle`: public ORACLE API and CLI plus lazily loaded GUI
  compatibility controllers. `matrix-chem` remains its scientific engine.
- `matrix-zaff`: dependency-light resident ZAFF backend. It loads immutable
  compiled fields and supplies separate analytic E, E+G and E+G+H execution
  paths, including sparse B-prime/nonstationary Hessian transformations and
  persistent large-system state. It is the sole owner of seed evaluation and
  read-only library resolution. LINK can use `zaff` instead of a QM backend.
- `matrix-epoc`: exclusive owner of ellipsoidal boundaries, CPCM reaction
  fields, finite-domain confinement and their analytic E/G/H evaluations.
  KEYMAKER constructs versioned EPOC requests; LINK and other tools consume
  the provider without owning duplicate formulas.

### Package capability registry

Keymaker's versioned registry covers all 41 packages independently of the
smaller set of desktop windows. It declares stable capabilities, execution
surfaces, artifact contracts, QM providers, native backends and portable
architecture fallbacks. Inspect it with:

```bash
matrix-keymaker --list-packages
matrix-keymaker --package-registry-json
matrix-gui --coverage-report
matrix-keymaker --host-snapshot-json
```

The protocol catalog is available separately from the package registry.
Use `matrix-keymaker --list-protocols` to list the approved protocols and
`matrix-keymaker --explain-protocol <id>` to inspect a protocol before use.

| Workflow | Command |
| --- | --- |
| LINK DPCS3 optimization and BDPCS3 correction | `matrix-keymaker --link-dpcs3-bdpcs3 request.json` |
| BDPCS3 correction of a saved DPCS3 geometry | `matrix link bdpcs3 input.xyz --out corrected.xyz` |
| LOCK composite rotational input | `matrix-keymaker --assemble-composite-rotational-input request.json` |
| Thermal rovibrational absorption from a saved TRINITY bundle | `matrix-keymaker --thermal-rovibrational request.json` |
| TRINITY radiative cascade with checkpoint reuse | `matrix-keymaker --radiative-cascade request.json` |
| SPARKS continuum response | `matrix-keymaker --sparks-response --help` |
| SPARKS fixed-photon photoelectron spectrum | `matrix-keymaker --sparks-photoelectron --help` |

Runtime availability is derived separately from the active environment:
installed source, external programs and configured remote candidates are
different facts. ORACLE Linux and MAC-STUDIO ARM64 require live, commit- and
ABI-qualified probes before work is submitted. See
[`docs/architecture/MATRIX_PACKAGE_CAPABILITY_REGISTRY.md`](docs/architecture/MATRIX_PACKAGE_CAPABILITY_REGISTRY.md).
Qualified N-node selection and remote staging/retrieval are specified in
[`docs/architecture/MATRIX_MULTI_HOST_EXECUTION.md`](docs/architecture/MATRIX_MULTI_HOST_EXECUTION.md).
NWChem discovery, structured local/remote launch and restart semantics are
described in
[`docs/manuals/nwchem_link_backend.md`](docs/manuals/nwchem_link_backend.md).
Keymaker is MATRIX's orchestrator and is therefore part of the same deployment:
the same checkout, virtualenv, configuration and commit are mandatory. Separate
`MATRIX-keymaker` installations are not supported.

For the ellipsoidal discrete/continuum workflow, this internal development
distribution adds the capabilities not shipped by LINK-standalone: solvent
preparation and boundary construction, fixed-boundary NVT and
volume/shape-changing NPT in MIFUNE, Metropolis/Wang--Landau and genetic
exploration in SENTINEL, and trajectory clustering in CYPHER. Keymaker exposes
these routes together with the spherical/ellipsoidal CPCM, optimization,
Hessian, IR, and electronic-spectroscopy menus. The MD/MC layer remains
in-house and will be released separately after completion and validation.

LCB25 geometries are managed as a reproducible local cache rather than
committed source files:

```bash
matrix lcb25 fetch
```

### Overlap fragment assembly

The overlap constructor keeps the stable command and the literal 20-atom
fragment limit:

```bash
matrix fragments assemble-overlap \
  'TARGET_SMILES' assembled.xyz \
  --fragment fragment-1.xyz \
  --fragment fragment-2.xyz
```

It uses a deterministic beam search followed by a joint rigid-pose fit of all
selected fragments. Every added fragment must share at least three
non-collinear heavy atoms by default. The output `assembled.xyz` is strict XYZ
for ORACLE, Avogadro, and other molecular viewers; the adjacent
`assembled.xyz.assembly.json` records one-based source/target mappings,
shared/new atoms, overlap RMSDs, per-atom provenance, search diagnostics, and
quality warnings. Use `--manifest PATH` to select another manifest name or
`--embed-assembly-section` when a MATRIX enriched XYZ is explicitly wanted.

The main tuning controls are `--workers`, `--beam-width`, `--pose-max-iterations`,
`--pose-tolerance`, `--max-overlap-rmsd`, and `--strict-quality`. Existing
calls need no changes: their defaults remain `--max-fragment-atoms 20` and
`--min-overlap-atoms 3`.

## Setting up and launching MATRIX

MATRIX requires Python 3.11 or newer. The supported shell setup works from any
directory or repository. Set `MATRIX_HOME` to the local clone, source the shell
helpers, and run `matrix-build`:

```bash
export MATRIX_HOME="$HOME/Documents/git/software/nano-MATRIX"
export MATRIX_VENV="$HOME/.venvs/matrix"
export MATRIX_AUTO_INSTALL_GUI_DEPS=1
source "$MATRIX_HOME/scripts/matrix_env.sh"
matrix-build
```

`matrix-build` is the first-install command. It prepares the Python runtime,
installs the MATRIX packages from the selected repository and starts Keymaker in
**system mode**. Keymaker asks where MATRIX and the project area reside, which external QM engines and
graphics programs (Avogadro, Molden, VMD and others) are available, and which
local or remote machines may be used with what processor, memory, GPU, Neural
Engine and concurrency limits. The answers and automatic discoveries are stored in the
reviewable `~/.config/matrix/environment.json` capability profile; a generated
shell environment is loaded for subsequent runs. The command then stops: it
does not create or execute a scientific project.

After the first build, `matrix-set` only loads the saved environment into the
current shell. Run `matrix-build` again whenever installations, external
machines or resource limits must be changed.

The autonomous MATRIX-GFN2 and native GFN-FF calculators are part of the
canonical MATRIX structure-refinement stack and do not require executable
paths. Dense, sparse and automatic MATRIX-GFN2 solver modes are implemented
inside the repository and fail closed when their qualification contract is not
satisfied; no third-party semiempirical library is a production fallback.
ARCHITECT compiles the complete internal GFN-FF model and LINK retains one
resident calculator for the optimization.  The optional `matrix-xtb[gfnff]`
binding exposes `libxtb/GFN-FF` only as an explicit parity oracle, never as a
production fallback.  KeyMaker reaches both production calculators through
LINK's single calculator registry.

Geometry initialization couples the method to the available structural
information. A supplied geometry marked `GOOD` is preserved. For a structure
with a trusted constitutional graph, ORACLE freezes the initial topology,
ARCHITECT constructs GFN-FF, and LINK preoptimizes in Cartesian coordinates
with one resident internal GFN-FF calculator.  If the topology is uncertain or
allowed to change, KeyMaker excludes force fields and runs resident MATRIX-GFN2
in Cartesian coordinates. ORACLE then perceives and freezes the
topology of the resulting basin.  The same certified topology is reused for
subsequent SMITH/SONIC construction.

On its first invocation, the runtime preparation can create the virtual
environment when needed and install NumPy/SciPy, RDKit and PySide6. It adds the
MATRIX packages and commands to the current shell without changing the current
working directory. Set `MATRIX_KEYMAKER_NONINTERACTIVE=1` for discovery-only
setup in automated environments.

For a persistent setup, put the four lines above in both `~/.zshrc` and
`~/.bashrc`, then reload the active shell:

```bash
source ~/.zshrc                 # zsh
# source ~/.bashrc              # bash
```

`matrix-gui` starts Keymaker in graphical **project mode**. It asks what the researcher
wants to achieve, creates the named project directory, and records the
interview, compiled intent, project brief, workflow decisions and provenance
there. A complete English or Italian request can provide the molecular source,
method, basis, backend, derivative policy, ECP requirement and execution
machine in one sentence. The guarded compiler asks only for missing fields,
while contradictory or underspecified requests remain blocked until the user
resolves them. An optional AI provider may propose the four typed intent fields,
but unknown fields, commands and authorization requests are discarded before a
deterministic verifier sees the proposal. The intent record can propose a
workflow but always carries `execution_authorized=false`. It uses the
capabilities and limits recorded by `matrix-set` to guide feasible choices.
`matrix-cli` provides the terminal route: Keymaker first asks whether to create
a guided project or use a CLI; an explicit CLI action is displayed and must be
confirmed before it is handed to the canonical `matrix` CLI.
`matrix-run` remains a compatibility alias for `matrix-gui`.

```bash
matrix-set                      # load the configured environment
matrix-gui                      # graphical Keymaker project guide
matrix-cli                      # terminal Keymaker asks what to do
matrix-cli contracts            # Keymaker reviews and confirms this CLI action
matrix-run                      # compatibility alias for matrix-gui
matrix-run-bg                   # detached graphical Keymaker
matrix-keymaker --projects-dir ./projects  # terminal version of the guided entry point
matrix-keymaker --list-workflows     # list the available end-to-end processes
matrix-keymaker --suggest-request msr_semiexperimental_refinement
                                # print an editable MORPHEUS request
matrix-keymaker --suggest-request hybrid_anharmonic_spectroscopy
                                # print the guarded DVR/GVPT2 request
matrix-keymaker --suggest-request electronic_population_analysis
                                # print an APOC population-analysis request
matrix-keymaker --suggest-request fragment_assembly
                                # print an overlap-assembly request
matrix-keymaker --suggest-request zaff_library_resolution
                                # print a shared-library/fallback request
matrix-gui --project-root ./projects/my-project
                                # resume conversation, plan and GUI workflow state
matrix-gui --coverage-report    # audit contracts, recipes, steps and GUI coverage
```

The graphical entry point presents the same canonical end-to-end workflow
catalog.  Selecting a process prepares an editable natural-language request;
the MORPHEUS templates distinguish an existing MSR data contract from the full
path starting with a molecular structure and a microwave reference.  Suggested
text never authorizes a costly calculation, changes a scientific threshold or
excludes an observation.

The desktop workflow tab binds scientific jobs to the persistent Keymaker plan,
records confirmation, attempts, completion or failure and exposes explicit
retry/recovery controls. Every workflow step opens its canonical scientific
panel. The system-capabilities tab derives enabled local/remote backends,
concurrency and resource summaries from the saved environment profile; missing
programs are disabled instead of failing after submission. APOC, ARCHITECT and
SENTINEL dashboards read their machine-readable artifacts and do not recompute
scientific results in the GUI.

This three-mode interface is operational: the system interview, persistent
capability profile, conversational project creation and auditable workflow
state are implemented. Scientific modules continue to own every calculation;
Keymaker interoperates with them through explicit contracts rather than
silently inventing results.

The frozen language-contract benchmarks cover both the explicit four-field
interview and free-form Italian/English requests, including incompatible
method/backend/basis combinations, ambiguity, remote execution and missing
information:

```bash
python tools/benchmarks/run_keymaker_intent_benchmark.py
```

The test accepts only the exact intent status and recipe and verifies that
language interpretation never grants execution authority.

The first complete scientific recipe is operational in both the GUI and the
terminal. Ask Keymaker to construct or visualize SONIC coordinates, create the
project, then select a structure file or enter a SMILES string. Keymaker runs
ORACLE perception, verifies topology, symmetry, synthons and primitive
coordinates, runs SMITH, checks the full `3N-6` rank and the motion diagnostics,
and only then enables the shared SONIC viewer. The native enriched structure,
human-readable coordinate report, Cartesian motion trajectories and all job
manifests remain inside the project workspace.

For a project already created with the `structure_to_sonic` recipe, the same
verified path can be run without Qt:

```bash
matrix-keymaker --project-root /absolute/path/to/project \
  --structure /absolute/path/to/molecule.xyz
# alternatively:
matrix-keymaker --project-root /absolute/path/to/project --smiles 'c1ccccc1'
```

The persistent execution state is written to
`state/structure-to-sonic.json`; the workflow contract remains in
`state/matrix-workflow.json`. A zero subprocess exit code alone is not accepted
as scientific completion: the required ORACLE/SMITH sections, diagnostics and
rank gates must all pass.

Complete substituted-ring reconstruction is likewise a native Keymaker recipe
in the GUI and terminal. ORACLE classifies ring attachment multiplicity,
SMITH transports every single-anchor component by a proper local-frame
rotation; fused and bridged multi-anchor systems are solved as one coupled
ring block. ORACLE rejects any changed bond or complete graph. A command-line
target is supplied as one comma-separated `N-3` Cartesian Cremer-Pople vector
(the `=` form also handles a leading negative component):

```bash
matrix-keymaker --structure /absolute/path/to/substituted-ring.xyz \
  --ring-index 1 \
  --ring-target-cp=-0.12,0.38,0.44 \
  --ring-output-dir /absolute/path/to/project/outputs/ring_reconstruction
```

The graphical recipe exposes the same source, ring index, target and optional
per-angle weights. Both routes write the complete reconstructed XYZ and a
`matrix.keymaker.ring_reconstruction.v1` audit manifest.  The composed fused
and bridged substituent gate is regenerated with
`python benchmarks/smith/substituted_polycyclic_reconstruction/run_validation.py`.

Hybrid large-amplitude spectroscopy is also a canonical Keymaker process. Its
plan covers stationary Hessian acquisition, relaxed SONIC path construction,
path-subspace validation, reduced transverse GVPT2, variational DVR/VCI and
final assembly. The graphical and terminal controllers can resume at the
immutable stationary/path-artifact boundary; they persist the selection
thresholds and stop rather than guess when the path assignment is ambiguous:

```bash
matrix-keymaker --project-root /absolute/path/to/project \
  --hybrid-fchk minimum.fchk \
  --hybrid-path-pair path_minus.xyzin path_plus.xyzin \
  --hybrid-anharmonic-log transverse.log \
  --hybrid-dvr-levels dvr_levels.csv
```

Omit the last two inputs to perform only the path partition and optionally
prepare a provider input with `--hybrid-checkpoint` and `--hybrid-route`.
Repeat `--hybrid-path-pair` for a coupled multidimensional path block. The
scientific contract and failure gates are documented in
[`docs/science/HYBRID_DVR_GVPT2_WORKFLOW.md`](docs/science/HYBRID_DVR_GVPT2_WORKFLOW.md).

The second executable recipe is geometry optimization:

```text
structure/SMILES → ORACLE → SMITH → explicit authorization
                 → LINK/backend → ORACLE reanalysis
```

Keymaker asks for the E/G/H backend, method, basis and keywords. The backend can
be explicit or `auto`: automatic selection considers the requested method,
derivative availability, configured local/remote engines and the current
efficiency policy, and shows its reason before authorization. It first tries to
preserve the requested method on another verified backend. If no configured
backend supplies the requested combination, it proposes a nearby method that
does; this is recorded as an alternative and execution remains blocked until
the user explicitly confirms the scientific change. Analytical and numerical
derivatives, external-basis support and verified ECP support are distinct
capabilities in the registry. For backends with
a verified serializer, a requested atomic basis is downloaded from the
[Basis Set Exchange](https://www.basissetexchange.org) in the selected code's
native format. The element-restricted file, source URL and SHA-256 manifest are
preserved in `inputs/basis_sets/`. xTB is correctly treated as not requiring a
Gaussian orbital basis. For eT, the Gaussian94 response is normalized as a
Libint `.g94` file and its local or remotely staged directory is passed to the
launcher automatically. Native named-basis backends without a verified BSE
path are reported explicitly. The full contract is documented in
`docs/architecture/ADR-0016-KEYMAKER-QM-BACKEND-AND-BASIS-RESOLUTION.md`.

Supported
providers are GDV/Gaussian 16, ORCA, Molpro, MRCC, CFOUR, xTB, PySCF, eT,
ARCHITECT/ZAFF and a protocol-compatible external evaluator. LINK can run in
the full SONIC space, a partial space defined by SONIC labels or a versioned
active-variable contract, or in Cartesian coordinates. The
calculation does not start until the user confirms the prepared request.

For a final LINK minimum optimization, Keymaker computes the default initial
curvature with the resident autonomous MATRIX-GFN2 calculator at the geometry handed
to the production stage. This operation evaluates a Hessian only; it does not
optimize the geometry and does not require Gaussian. If the input geometry is
classified as unsuitable for direct refinement, Keymaker first performs a
separate loose MATRIX-GFN2 preoptimization in Cartesian coordinates, constructs
SONIC only after that basin-search stage, and then evaluates the xTB Hessian at
the accepted geometry. An explicit user Hessian or an explicit request to use
LINK's internal curvature model overrides this default.

For a project created with the `geometry_optimization` recipe:

```bash
matrix-keymaker --project-root /absolute/path/to/project \
  --structure /absolute/path/to/molecule.xyz \
  --backend orca --method PBE0 --basis def2-TZVP \
  --approve-costly
```

With `--execution remote`, Keymaker requires an SSH host (normally supplied by
`matrix-build`) and warns the user to activate any required VPN before the
authorization. The complete LINK process is detached with `nohup` in the
configured remote MATRIX checkout. The local job only polls its status and
fetches the optimized xyzin, optimizer summary, trajectory and logs; closing
the GUI does not terminate the remote calculation. The final result is
accepted only when `optimizer_summary.json` reports convergence and a fresh
ORACLE perception verifies the optimized structure. Persistent state is in
`state/geometry-optimization.json`.

Every newly created project also has an append-only orchestration ledger at
`state/keymaker-provenance.jsonl`. It connects the compiled intent, workflow,
capability profile, backend decision, explicit authorization and job-state
transitions to the existing scientific manifests by path and SHA-256 checksum.
The hash chain can be verified without duplicating coordinates or numerical
results. Restarts append a new event instead of rewriting the failed attempt.
The contract and trust boundary are specified in
`docs/architecture/ADR-0019-KEYMAKER-PROVENANCE-LEDGER.md`.

```bash
matrix provenance /absolute/path/to/project
matrix provenance /absolute/path/to/project --json
```

Useful checks and cleanup are:

```bash
matrix-run-check
matrix-test-all
matrix-unset
```

`matrix-unset` restores the shell state saved before `matrix-set`. Override
`MATRIX_RUN_LOG` to choose a different background-GUI log file.

Full MATRIX installation notes, including visualization programs
Avogadro, Molden, MOrbVis browser fallback and XQuartz setup, are in
[`docs/INSTALL_MATRIX.md`](docs/INSTALL_MATRIX.md).

Release candidates can also be built once as a coherent local wheelhouse,
avoiding one Git clone per subpackage.  The installer chooses the destination:

```bash
export MATRIX_WHEELHOUSE=/path/to/your/matrix-wheelhouse
python "$MATRIX_HOME/tools/build/build_matrix_wheelhouse.py" "$MATRIX_WHEELHOUSE"
```

The manifest records the exact Git revision and SHA-256 digest of every wheel;
the complete release procedure is in
[`docs/RELEASE_MATRIX.md`](docs/RELEASE_MATRIX.md).

ORACLE is also installable independently of the MATRIX checkout. The release
builder creates the four-wheel scientific base (`matrix-core`, `matrix-chem`,
`matrix-qm` and `matrix-oracle`), examples, configuration template and
provenance manifest:

```bash
python "$MATRIX_HOME/tools/build/build_oracle_release.py" /path/to/oracle-release
python "$MATRIX_HOME/tools/audit/verify_oracle_install.py" /path/to/oracle-release
python -m pip install --find-links /path/to/oracle-release/wheels matrix-oracle
oracle doctor
oracle examples /path/to/oracle-examples
oracle analyze /path/to/oracle-examples/benzene.xyz -o benzene.xyzin \
  --report benzene.oracle.json --snapshot benzene.topology.json
```

The complete standalone contract is in
[`docs/ORACLE_QUICKSTART.md`](docs/ORACLE_QUICKSTART.md).

BANE (Barrierless and Activated Network Evaluation) names the kinetics family: BANE-A for activated reactions, BANE-B for barrierless capture, and BANE-N for chemical master equations. All three use `matrix-kinetics`.

The active and planned MATRIX tool names, acronyms and ownership boundaries are
summarized in
[`docs/architecture/MATRIX_TOOL_ACRONYMS.md`](docs/architecture/MATRIX_TOOL_ACRONYMS.md).
Their standard sequence of use is summarized in
[`docs/architecture/MATRIX_TOOL_WORKFLOW.md`](docs/architecture/MATRIX_TOOL_WORKFLOW.md).

Tool contracts, manual links and missing-section guidance are available from
the same metadata used by the GUI:

```bash
matrix help
matrix help gf --xyzin molecule.xyzin
matrix manuals SMITH --format markdown
matrix properties summary molecule.xyzin
```

The new desktop shell can open the complete project dashboard or one tool
window directly:

```bash
matrix gui
matrix gui ORACLE molecule.xyzin
matrix gui SMITH molecule.xyzin
matrix gui LINK molecule.xyzin
matrix gui MORPHEUS molecule.xyzin
matrix gui TRINITY molecule.xyzin
```

The extracted windows share one project and one asynchronous job runner.
ORACLE creates and validates a new `xyzin`, ending with perception, synthons,
atom classes, the canonical primitive/B source and optional posterior
CV/BL1/PL1 structural improvement. Force-field construction is owned by
ARCHITECT; the resulting force-field family is ZAFF. The ORACLE structural-
improvement tab therefore contains a separate ARCHITECT hand-off rather than
force-field controls. ARCHITECT derives the force field when a Cartesian
Hessian is present. Its compiler compares redundant PIC and nonredundant SONIC
Pareto families at equal projected-Cartesian eigenvalue error, counting both
diagonal parameters and retained couplings. SONICs use local center/ring SALCs
without global point-group projection. Before fitting the bonded model,
ARCHITECT also implements the same-geometry `L0+L1`, `L1+L2`, and
`L0+L1+L2` derivative contracts documented in
[`docs/science/ZAFF_MULTILEVEL_DERIVATIVE_LADDER.md`](docs/science/ZAFF_MULTILEVEL_DERIVATIVE_LADDER.md).
The L2 `±2h` energy extension is optional; L1 diagonal quartics use the three
energies and three gradients already present at `0,±h`.
Its shared surface solver supports factorized observation weights, fixed QM
coefficients, exact linear constraints and complete rank/SVD, influence and
covariance diagnostics; see
[`docs/science/ARCHITECT_CONSTRAINED_SURFACE_FIT.md`](docs/science/ARCHITECT_CONSTRAINED_SURFACE_FIT.md).
The same contract fits scalar, vector and tensor property surfaces jointly,
including component-local selection rules, exact cross-component relations and
analytic first/second derivatives of the chosen basis. The end-to-end H2O
benchmark transforms FCHK Cartesian dipole derivatives to a symmetry-constrained
ARCHITECT surface and lets TRINITY recover the reference harmonic IR intensities:

```bash
matrix trinity ir-from-fchk tests/fixtures/gf/h2o.fchk \
  --output h2o.ir.json --surface-output h2o.dipole-surface.json
```

The reproducible contract is documented in
[`benchmarks/architect/h2o_dipole`](benchmarks/architect/h2o_dipole/README.md).
ARCHITECT subtracts the analytic
electrostatic and UFF 6-12 van der Waals contributions after projecting the QM
and correction Hessians separately into its redundant PIC primitives. The
energy, gradient and Hessian follow analytically from the radial chain rule;
atom and primitive types require agreement of both continuous synthon
descriptors and local Hessian fingerprints. ARCHITECT keeps the canonical
residual-QM diagonal constants exact and protects large or near-resonant
off-diagonal terms using VPT2-like mixing and second-order-shift indices.
Protected terms retain their exact QM values; only the smaller, physically
ambiguous coupling tail may be compressed numerically. A fully exact-term
truncation and the earlier fully refitted screening model remain separate
controls. Coupled torsions are marked for a possible two-dimensional Fourier
potential. Typed \(R_0\), \(\theta_0\) and torsional phases are refitted so the
bonded force cancels the electrostatic plus vdW force at the QM equilibrium
geometry. Torsions are serialized as explicit multi-term cosine/sine Fourier
models.  A conditioned two-periodicity seed, adapted from the HessFit local
construction, matches the required first and second derivatives; local
ORACLE/SMITH chemistry selects `(2,3)` or `(1,2)`.  Singular or strongly
amplified solutions use an exact phase-flexible fallback and are marked as
requiring a torsional scan rather than emitting spurious barriers.
Ordinary valence angles default to a locally fitted cosine function while
linear centers retain two regular orthogonal bends. Stretching can be harmonic,
Morse, or inverse-distance; the Morse range combines continuous bond order and
synthon covalent radii. ARCHITECT can emit an exact Gaussian 16 `SoftOnly` MM input
for the representable subset and rejects lossy translations explicitly.
The resident `matrix-zaff` runtime supplies E, E+G or E+G+H directly to LINK
and SENTINEL as an alternative to a QM backend; ordinary evaluation never
imports ARCHITECT. TRINITY instead maps the same corrections into its
non-redundant SONIC basis.
APOC (Atomic and Pairwise Observables from the Charge density) converts a QM
density or complete molecular orbitals into the backend-independent
`#QM_POPULATION` contract: Hirshfeld/CM5 charges and the complete Mayer matrix.
Its native TREXIO electronic-state contract additionally preserves the AO
metric, basis, orbitals, occupations, density matrices and TD transition
densities. Molden is retained only as a migration input. Natural orbitals and
backend-independent recanonicalization are therefore reusable by subsequent QM
codes, while TD optimizations can detect root switching from transition-density
overlaps and assignment margins.
ORACLE uses this paired level when it is present and otherwise uses its unique
geometry-only electronegativity/Pauling level. ARCHITECT/ZAFF instead requires
APOC CM5/Mayer data because a QM Hessian is already mandatory; a different
population model is accepted only as an explicitly labelled override.
Mulliken charges are never substituted silently. The charge vector and complete
UFF parameter provenance are frozen in the project. SMITH consumes
ORACLE topology, symmetry and PIC state. LINK exposes both its geometry optimizer and the frozen
SENTINEL protocol: the optimizer selects a QM backend or external evaluator,
method, basis, route/keywords, electronic state, Cartesian/SONIC active space,
convergence and restart policy, then writes a new optimized `xyzin`. An explicit
checkbox adds the distinct CV exponential energy, analytic gradient and Hessian
to every LINK backend evaluation. Large SONIC moves use finite acyclic-torsion
and rigid-fragment predictors, followed by a damped hard-coordinate correction
in the soft null space. Ring-puckering components use local per-ring predictors:
SMITH evaluates only the required RPck values and B rows, and LINK restricts
them to Cartesian columns of that ring. For paired isolated-ring components it
keeps the small polar amplitude `QPck` fixed and changes only `PhiP`. Neither the
complete Wilson B nor its pseudoinverse is required by the RPck predictor.
Inversions and mixed soft
coordinates use configurable continuation. The
deterministic non-genetic SENTINEL mock remains available in a separate tab.
eT is exposed as a native LINK evaluator for ground-state energies and for
CCS/CC2/CCSD/CC3/CCSDT excited-state roots. HF and ground- or excited-state
CCSD can supply analytical Cartesian gradients, while LINK can instead
construct an adaptive numerical gradient from parallel energy evaluations
along totally symmetric SONICs. It uses one-sided differences far from the
minimum, two-sided differences in the final region, and
curvature/noise-balanced hard/soft steps. Geometry decisions and restart
remain LINK responsibilities in both cases.
APOC, not the QM engine, owns the common CM5/Mayer population contract.
MORPHEUS and TRINITY expose their principal fit, GF/scaling and VPT2/VCI
workflows without embedding scientific algorithms in Qt widgets.

ORACLE's **Remote QM — oracle** tab submits prepared Gaussian 16 or ORCA
inputs through the configured SSH alias. Submission always requires an
explicit confirmation so that the user can activate the VPN first. The remote
calculation runs independently in the background; MATRIX polls its state,
retries temporary connection failures, fetches the native output, and notifies
the user at normal termination. Closing MATRIX stops local monitoring but does
not terminate the remote calculation.

The demanding `test_molecules` corpus is versioned under
`tests/fixtures/test_molecules` for SMITH/parser regressions. `gicforge` remains
only as a command-line compatibility alias.

```bash
matrix smith corpus
matrix smith corpus-audit
matrix smith corpus --format paths --suffix .inp
```

Fragment workflows are planned against existing topology/synthon sections:

```bash
matrix oracle analyze molecule.inp -o molecule.xyzin
matrix fragments plan molecule.xyzin
matrix fragments build molecule.xyzin
```

Validation is the gate before SMITH:

```bash
matrix validate molecule.xyzin
matrix smith plan molecule.xyzin --symmetrize --sycart
matrix smith build molecule.xyzin --symmetrize --sycart
matrix smith build molecule.xyzin --local-salc
matrix smith bmatrix molecule.xyzin bmat.out
matrix smith motions molecule.xyzin
matrix smith view molecule.xyzin
matrix gicforge gaussian-input molecule.xyzin job.gjf
```

SMITH builds the SONIC coordinate model once, freezes it in `#GIC`, and then
reuses that contract for values, B matrices, Gaussian `ReadAllGIC` export,
TRINITY and refinement.  Optional `#SONIC_SEMANTIC` requests can protect named
coordinates or define derived observables, but Gaussian-style GIC text remains
an export format rather than the MATRIX source of truth.

The public `matrix-gf` constructors symmetry-adapt freshly generated SONIC
contracts by default.  Degenerate non-Abelian partner rows therefore retain a
common molecular-irrep label; for example, staggered ferrocene produces a
full-rank 57-row `D5d` contract spanning `A1g`, `A2g`, `E1g`, `E2g`, `A1u`,
`A2u`, `E1u`, and `E2u`.  Pass `symmetrize=False` only for an explicit native-GIC
or legacy comparison.

`--local-salc` (also available as **Local pseudosymmetry (A1 first)** in the
SMITH window) builds deterministic center-, bond- and ring-local SALCs from the
frozen ORACLE ligand classes. The normalized local A1 combination is considered
first, followed by canonical orthogonal contrasts. These are pseudogroup labels,
not molecular irreps: exact point-group projection remains the final authority.
The Fortran backend exposes the identical construction with `LOCSALC`; its
historical `LOCSVD` path remains available only for comparison.

For coordination numbers 5--9, SMITH can recognize named polyhedral templates
from rotation- and permutation-invariant pair-cosine patterns.  Any coordination
number above four also has a template-independent ligand-equivalence fallback;
the Python algorithm has no coordination ceiling and the bundled Fortran build
has a compiled capacity of 32.  A template is accepted only when its RMS score
passes the absolute threshold and is separated from the next candidate by the
ambiguity margin. Otherwise SMITH records `AMBIGUOUS` or `OUT_OF_RANGE` and uses
the generic fallback. The selected decision, score, margin and thresholds are
frozen in `#GIC` diagnostics for LINK and other consumers.

The CLI and the **Local symmetry** SMITH tab expose
`--local-zeff-tolerance`, `--local-distance-tolerance`,
`--local-template-rms-threshold`, `--local-template-margin` and
`--local-angle-class-tolerance`. Reproducible CN 6 and CN 8 examples are in
`examples/local_pseudosymmetry/`.

Every local-domain diagnostic also reports the signed distance from the
effective-number, radial-shell, template-RMS and template-margin decision
boundaries. Decisions within ten percent of a configured tolerance are marked
`NEAR_RMS`, `NEAR_MARGIN` or `NEAR_BOTH`; the coordinate identity is still
frozen, but downstream tools can distinguish a robust assignment from a
threshold-sensitive one. Exocyclic torsions use the complete locally
equivalent signed orbit only when its analytic Wilson row has nonzero rank and
passes the stability threshold. Otherwise SMITH records the failed test and
deterministically falls back to `ONEDIH`.

The complete analytic B matrix can be checked independently for every final
SONIC, including SALCs and composite ring coordinates:

```python
from matrix_smith import audit_gic_b_matrix_derivatives
audit = audit_gic_b_matrix_derivatives(definition)
assert audit.passed
```

The audit compares each full chain-rule row with a central Cartesian finite
difference on the same local angular branch and reports errors by coordinate
family. Pagodane (C20H20) and indane (C9H10) are permanent ORACLE/SMITH
publication fixtures; they close at ranks 114 and 51 and exercise fused/caged
ring, butterfly and puckering families.

Every user-facing SMITH `build` also writes a sibling `<name>_sonic` directory.
`sonic_coordinates.txt` expands each SONIC into its primitive formula; ring
puckering coordinates additionally list the ordered ring and every contributing
endocyclic torsion with its coefficient. For each coordinate, `motions/`
contains a three-frame XYZ trajectory (`-Delta`, reference, `+Delta`) and a TSV
Cartesian vector `x(+Delta)-x(-Delta)`. `sonic_motions.xyz` collects all
trajectories and `sonic_diagnostics.json` provides the machine-readable index.
SMITH uses 0.05 angstrom for distances, 5 degrees for ordinary angular
coordinates and 0.10 radian for ring puckering; the `smith motions` command can
override these values. These are visualization motions evaluated with the B
matrix frozen at the reference structure: `dx = pinv(B) e(k) Delta` and
`x(+/-) = x0 +/- dx`. Thus the two Cartesian frames are exactly symmetric and
all other SONICs are frozen to first order; no nonlinear back-transformation is
attempted. The optional `--metric mass-weighted` right inverse minimizes the
mass-weighted Cartesian norm instead of the ordinary Euclidean norm. Its mass
provenance is explicit: `--mass-source` selects average masses, default
spectroscopic isotopes, masses stored in `#CARTESIAN_HESSIAN`, or a named
`#ISOTOPOLOGUES` record; `auto` prefers Hessian masses and otherwise preserves
the average-mass default. The
mathematical `Delta` is independent of the viewer amplitude: the GUI normalizes
each half-vector to the user-selected maximum atomic displacement in angstrom.
The generated mathematical step is reduced when necessary to keep the maximum atomic
displacement below 0.10 angstrom, preserve perceived topology and limit bond
distortion. Full ORACLE topology perception is retained for both accepted
frames. Because the frames belonging to different SONICs are independent,
these perceptions can run in a process pool. The SMITH GUI reports the detected
processor count and lets the user choose how many processes to use; the CLI
equivalent is `--topology-workers auto|N`. Automatic mode is the default: it
keeps small coordinate sets serial and grows conservatively to at most eight
processes; `0` explicitly selects all available processors. The GUI shows
completed/total perceptions and elapsed time and can cancel the whole process
group. Each verified SONIC is committed atomically to
`oracle_perception_cache.json`, so a cancelled or repeated calculation resumes
without redoing compatible checks. Geometry, B matrix, metric or safety-setting
changes invalidate the cache; `--no-topology-cache` disables it. Results and
files are always emitted in coordinate order, independently of completion
order. Worker failures identify the SONIC, frame and retry attempt. The v2 JSON
manifest records worker, cache and executed/reused-check provenance together with
`CONSTANT_REFERENCE_B_PSEUDOINVERSE`, the
pseudoinverse cutoff, metric, mass provenance, topology-check count and whether
the requested step was reduced; readers remain compatible with v1. Each
coordinate also records a row-normalized conditioning indicator, Cartesian
amplification, participation ratio, significant atoms and the atom with the
largest displacement, together with its local domain, pseudogroup and local
irrep when a local SALC was used.

`matrix smith view molecule.xyzin` opens the same MATRIX Motions tool available
from the **Motions** tab of the SMITH GUI. Its selector can be filtered by text,
coordinate family, local domain, local pseudogroup and global/local
total-symmetry character, and switches between individual SONIC coordinates and
normal modes. The embedded viewer animates
the negative/reference/positive geometries, can overlay Cartesian displacement
vectors, rotates and zooms interactively, and saves the displayed geometry.
Atoms defining the selected coordinate are highlighted; ring coordinates show
the canonical ring order, phase/irrep and primitive coefficients, with gold
bonds and displacement arrows.
Normal modes are obtained by translation/rotation projection and diagonalization
of the mass-weighted `#CARTESIAN_HESSIAN`. A frozen-SONIC Hessian can instead be
loaded from JSON, NPY or a plain square text matrix:

```bash
matrix smith view molecule.xyzin --source normal-sonic \
  --sonic-hessian molecule.sonic-hessian.json
```

At a stationary point the TRINITY/GF viewer service applies
`H_x = B.T H_q B` before the common mass weighting. Away from stationarity the
JSON must also provide the SONIC gradient and ARCHITECT's Cartesian
gradient-curvature correction; MATRIX rejects a nonzero gradient without that
term. This visualization path does not make Hessian transformation part of
SMITH.

SMITH can also start from one extended XYZ file: the first part is a standard
XYZ block, followed by optional `#SMITH` directives. ORACLE and SMITH use the
Gaussian argument and sign convention
`U(center,plane1,plane2,out_of_plane_atom)` for native angular umbrella
coordinates. The signed-height primitive `H` is accepted as an explicit
Gaussian-native alternative but is not generated automatically. Gaussian 16
compatibility with older inputs remains an export-only translation:
`smith gaussian-input ... --g16` can convert native `U` coordinates into the
corresponding improper dihedral and expands unsupported multi-dihedral
combinations in the generated `.gjf`.
The frozen `xyzin` contract is unchanged and is used to interpret the optimized
Cartesians afterwards.

```bash
smith standalone molecule.smith.xyz molecule.xyzin
smith gaussian-input molecule.xyzin molecule_g16.gjf --g16 \
  --route "#p hf/sto-3g opt=(readallgic,calchffc,maxcycle=80)"
```

A relocatable release kit and a fresh-environment verification can be built in
directories chosen by the installer; no path from the development machine is
embedded:

```bash
python tools/build/build_smith_release.py /path/chosen/by/the/user/smith-release
python tools/audit/verify_smith_install.py /path/chosen/by/the/user/smith-release
python -m pip install --find-links /path/chosen/by/the/user/smith-release/wheels matrix-smith
```

The release gate exercises SF6, square-antiprismatic ZrF8, a formic-acid--water
pseudo-bond complex and an eta3-allyl palladium model through SMITH, Gaussian
16 export, LINK consumption and MORPHEUS consumption.

LINK delegates next-point selection to SENTINEL through the
frozen LINK-SENTINEL v1.0 protocol. LINK retains ownership of projection,
SONIC-to-Cartesian realization, authorized calculator profiles, batch execution
and evaluation restart. `matrix-sentinel` supplies restartable sequential,
genetic and Monte Carlo strategies; the collaborator kit retains dependency-free
mock implementations, schemas, examples and a validator:

```bash
python tools/link_sentinel_v1/make_bundle.py /tmp/link-sentinel-v1-kit
python packages/matrix-link/examples/link_sentinel/water_2d/run_example.py \
  --run-dir /tmp/matrix-water-link-sentinel
```

QM adapters and Gaussian job helpers are available directly:

GDV is the native Gaussian-family execution backend on MATRIX development
machines.  `matrix-set` exports `ORACLE_GAUSSIAN_EXE=matrix-gdv`; the portable
launcher discovers the local GDV installation and initializes its runtime
directories before execution.  Gaussian 16 remains available only as an
explicit compatibility target for files delivered to external users.

```bash
matrix gaussian summary gauin.log
matrix gaussian status .
matrix gaussian run .
# Explicit compatibility override only:
matrix gaussian run . --executable g16
matrix gaussian formchk gicforge.chk gicforge.fchk
matrix gaussian fchk-summary gicforge.fchk
matrix gaussian semidiagonal-input cubic.gjf --oldchk optimized.chk \
  --route "#p B3LYP/6-31G(d)"
matrix gaussian semidiagonal-summary cubic.log --json
matrix gaussian semidiagonal-promote cubic.log molecule.xyzin
matrix gaussian promote-fchk gaussian.fchk molecule.xyzin
matrix gaussian promote-rovib gauin.log molecule.xyzin
matrix molpro status molpro_workdir
matrix molpro run molpro_workdir --input molecule.com
matrix molpro promote molpro.out molecule.xyzin
matrix orca status orca_workdir
matrix orca run orca_workdir --input molecule.inp
matrix orca summary orca.out
matrix orca promote orca.out molecule.xyzin
matrix mrcc promote mrcc.out molecule.xyzin
```

The semidiagonal Gaussian workflow starts from an optimized checkpoint, writes a
two-link `freq=vibrot` / `freq=(numer,readharm,vibrot)` input plus a manifest,
then promotes the completed log into `#VIBRATIONAL`, `#ROTATIONAL`,
`#DELTABVIB` and `#SEMIDIAGONAL_CUBIC`. The summary and wrapper-promote
commands provide text or JSON checks for linearity, `Beq`, `DeltaBVib`, its
harmonic/Coriolis/anharmonic components and the number of converted
semidiagonal cubic terms.

Remote QM jobs on `oracle` use the same launcher contract, with SSH/SCP used
only as transport and no private parser on the remote machine:

The capability profile keeps the integrated MATRIX/Keymaker checkout
(`remote_root`, normally `~/MATRIX`) separate from the operational QM service
and job spool (`qm_root`, normally `~/matrix`).

```bash
matrix qm remote-submit job.gjf --engine gdv32 --host researcher@oracle.example.invalid
matrix qm remote-status --host researcher@oracle.example.invalid
matrix qm remote-fetch JOB_NAME --host researcher@oracle.example.invalid --dest runs
matrix qm remote-fetch JOB_NAME --host researcher@oracle.example.invalid \
  --dest runs --promote molpro --xyzin molecule.xyzin
matrix qm remote-fetch JOB_NAME --host researcher@oracle.example.invalid \
  --dest runs --promote orca --xyzin molecule.xyzin
```

Thermo and rovibrational utilities run from the same enriched `xyzin` state:

```bash
matrix thermo molecule.xyzin
matrix rovib rotational molecule.xyzin --out rotational.report
matrix lock rotor-spectrum molecule.xyzin --out rotational.csv \
  --plot rotational.svg --table rotational.tex
matrix rovib vibin molecule.xyzin --fchk gaussian.fchk
matrix rovib coriolis molecule.xyzin --out coriolis.report
matrix rovib qcent molecule.xyzin --out qcent.report
matrix rovib one-mode --log vibrot.log --fchk harmonic.fchk \
  --mode 1 --axis A --out mode1.json
matrix rovib import-external molecule.xyzin ceditt_or_alpha.json
matrix rovib dos molecule.xyzin --out dos_vib.dat \
  --q-out vib_qt.dat --number-out n_vib.dat
matrix rovib dos-rovib molecule.xyzin --out dos_rovib.dat \
  --q-out rovib_qt.dat --number-out n_rovib.dat
matrix kinetics single reactant.xyzin ts.xyzin \
  --reactant-dos reactant.dos_rovib.dat --ts-dos ts.dos_rovib.dat \
  --barrier-cm1 12500 --tunneling wigner
matrix kinetics collision --mass-a-amu 32 --mass-b-amu 50 \
  --radius-a-angstrom 1.8 --radius-b-angstrom 2.45 --temperature 298.15
matrix kinetics gorin --mass-a-amu 1 --mass-b-amu 1 --c6 1 \
  --temperature 298.15
matrix kinetics nonadiabatic --reduced-mass-amu 13.31 \
  --spin-orbit-cm1 44.8 --gradient-difference-ha-angstrom 0.1318 \
  --crossing-energy-cm1 1419 --q-mecp 1.19406e15 \
  --q-reactants 1.15586e16 --temperature 298.15
matrix gf --xyzin molecule.xyzin
matrix vpt2-vci --xyzin molecule.xyzin --run-dir runs/vpt2_vci
matrix vpt2-vci --zaff-force-field field.zaff.json \
  --zaff-xyzin molecule.xyzin --run-dir runs/zaff_qff --zaff-fit-only
matrix vpt2-vci --collect molecule.xyzin
matrix dvr prepare scan.log --outdir runs/dvr --xyzin molecule.xyzin
matrix dvr run scan.log --outdir runs/dvr --xyzin molecule.xyzin
matrix dvr run --xyzin molecule.xyzin
matrix dvr collect molecule.xyzin
```

The optional normal-mode QFF projection of a precompiled ZAFF field is owned by
TRINITY: GF fixes the harmonic normal modes, paired dimensionless
normal-coordinate points are evaluated by the resident ZAFF local-SONIC E/G
runtime, and a simultaneous energy/gradient fit produces the full cubic plus
semi-diagonal quartic normal-mode QFF. This projection does not construct,
modify or reserialize ZAFF: ARCHITECT is the sole ZAFF constructor and
serializer. The harmonic block is never refitted. LINK is not involved unless
an external distributed point service is explicitly selected.

TRINITY retains paired Cartesian and curvilinear spectroscopic channels. SONIC
GF modes and the corresponding potential/kinetic derivatives are used for
curvilinear VPT2/GVPT2, while Cartesian property derivatives are preserved for
intensities and independent validation. The full resonance and polyad contract
is specified in
[`docs/science/TRINITY_CURVILINEAR_GVPT2_CONTRACT.md`](docs/science/TRINITY_CURVILINEAR_GVPT2_CONTRACT.md).

For microwave refinement, `curvilinear_deltabvib_from_definitions` transforms
one nonredundant SONIC F2/F3 field into the isotope-specific GF bases and
contracts the metric, Coriolis and potential contributions. TRINITY writes the
results into `DELTAVIB_MHZ` in the canonical XYZin `#ISOTOPOLOGUES` section.
MORPHEUS treats complete entries as a cache; if any requested correction is
absent it invokes `TrinityDeltaBVibService`, lets TRINITY select an available
gradient- or Hessian-based provider in Cartesian normal modes or SONIC GF
modes according to the downstream purpose, fills the missing rows, rereads
XYZin and continues. It never calculates the correction itself or averages
independent representations.

The provider-independent assembly command is:

```bash
matrix hybrid-vibrations --fchk minimum.fchk \
  --path-pair path_minus.xyzin path_plus.xyzin \
  --anharmonic-log transverse.log --dvr-levels levels.csv \
  --report hybrid.json --csv hybrid.csv
```

### Relaxed Qim paths with curvilinear SONIC modes

LINK can realize and protect a delocalized saddle-point imaginary mode in a
frozen SONIC contract, while GF constructs the transverse generalized normal
modes. At stationary points the Cartesian and curvilinear definitions
coincide. At nonstationary path points MATRIX retains the gradient-dependent
curvature of the internal-coordinate transformation by differentiating the
internal gradient; this is essential for avoiding artificial mixing of
downhill path motion into transverse vibrations. The resulting force field is
projected into the `3N-7` SONIC subspace perpendicular to the path.

The implementation, equations, ownership boundaries, and current validation
status are documented in
[`docs/science/QIM_CURVILINEAR_SONIC_PATH.md`](docs/science/QIM_CURVILINEAR_SONIC_PATH.md).

## Migration Rule

Scientific behavior is migrated package by package. Existing `oracle_*`
imports stay valid until MATRIX-native tests cover the new public APIs.

## Core Architecture Rule

MATRIX modules must not reinvent shared operations. Common tasks such as
sectioned XYZ I/O, atom and isotope data, topology, symmetry, GIC construction,
QM-program parsing, backend execution and manifests belong to shared libraries.

Geometry and QM-program parsers are unified: they return shared MATRIX models
and live in parser packages, not GUI or workflow modules.

The preprocessing entry point is the ORACLE import adapter: it imports external
sources and writes an Avogadro-compatible enriched XYZ. During normal
preprocessing it invokes the ORACLE perception layer, which determines symmetry
with explicit thresholds, builds topology once, and saves descriptors/synthons
for downstream tools. SMILES imports are parsed internally by SWITCH, which
preserves aromaticity, charges, ring closures and declared stereochemistry and
builds a deterministic Cartesian seed. GFN-FF can subsequently relax that seed
through LINK. RDKit is used only by explicitly selected legacy MMFF/UFF modes
and optional 2D depiction/conformance tests. The legacy `matrix link preprocess` and `babel`
subcommands remain compatibility aliases for this import/preprocessing path;
the scientific name LINK is reserved for SONIC-based minimum/TS optimization,
coordinate realization and E/G/H evaluation.

SENTINEL treats deterministic scans, genetic populations, Monte Carlo chains
and fitted-field acquisition as strategies over one `PES_EXPLORATION` mode.
LINK's transient SONIC basis uses
`retained_group=C1` unless the user declares a symmetry common to every point;
exocyclic torsions remain single, uncombined dihedrals. ORACLE independently
perceives and symmetrizes every realized Cartesian point before E/G/H
evaluation, without changing the frozen exploration coordinates.

Python and strict Fortran77 implementations may intentionally coexist for the
same scientific kernel. In that case they are backends behind one MATRIX service
contract, with shared schemas, shared enriched XYZ sections and shared
regression or identity tests.

The enriched XYZ file is the canonical communication object between modules:
tools append or replace their own uppercase sections and preserve all unrelated
sections. See
`docs/architecture/ADR-0001-SHARED-LIBRARIES-AND-XYZ-CONTAINER.md`.

Scientific tools also support standalone `xyzin` mode: a sufficiently populated
enriched XYZ can be passed directly to MORPHEUS, TRINITY, Thermo, DVR or
anharmonic workflows without rerunning the whole ORACLE import/perception
pipeline.

```bash
matrix rovib summarize molecule.xyzin
```

## Workspace Contract

Project workspaces use:

```text
inputs/
runs/
outputs/
reports/
cache/
logs/
```

Every workflow run writes an `oracle.run.v1` manifest containing input/output
paths, SHA256 hashes, parameters, backend metadata and status.
