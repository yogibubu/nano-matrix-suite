# nano-MATRIX operations and deployment guide

Status: current operational contract.

## Purpose and authority

This is the single operational entry point for installing, starting, updating
and qualifying nano-MATRIX on a portable Mac, MAC-STUDIO and qualified Linux
nodes. Detailed scientific methods
remain in their owner documentation and accepted architecture decisions.

When prose and executable contracts differ, the following machine-readable
sources are authoritative, in this order:

1. `matrix_core.operation_registry` for the unique owner of an operation;
2. `matrix_core.package_registry` for static package capabilities;
3. `matrix_core.host_capabilities` for observed node capabilities;
4. `matrix_core.host_routing` for execution placement;
5. package metadata for required and optional dependencies.

Historical release reports are evidence for a particular commit, not current
configuration. A host name is only an identity and never selects a scientific
algorithm.

## Non-negotiable invariants

- Every node runs the same committed source and artifact schemas.
- Native extensions and wheels are rebuilt on each operating-system,
  architecture and Python-ABI tuple; they are never copied between nodes.
- Each operation has one owner API. GUI, CLI, Keymaker, scripts, benchmarks
  and remote workers are clients of that API.
- Host differences are capability records, not branches in scientific code.
- Missing capabilities fail closed with diagnostics. Routing may change the
  eligible machine but never silently change the requested scientific method.
- There are no molecule-specific, hostname-specific, user-specific or
  absolute-path patches in production code.
- SWITCH is the primary molecular-input implementation. RDKit is an optional,
  centrally owned fallback only for a typed SWITCH unsupported-feature result.
- ZAFF means Zoomable Asymptotically-Correct Force Field. New code, commands,
  files and schemas use only `matrix-zaff`, `matrix_zaff` and `matrix.zaff.*`.

## Canonical operation boundaries

The complete registry is queryable from `matrix_core.operation_registry`.
This compact table covers the boundaries most relevant to daily operation.

| Operation | Canonical owner | Boundary |
| --- | --- | --- |
| Environment and paths | `matrix-core` | One persistent environment profile; packages do not read private host profiles. |
| Host qualification | `matrix-core` | Reports observed facts and compatibility; it does not select a method. |
| Execution routing | `matrix-core` | Sole capability- and load-aware placement policy. |
| Keymaker | `matrix-gui` | Orchestration, approval and presentation; no scientific kernels. |
| Name/SMILES input and seed construction | `matrix-switch` | Produces normalized molecular input for ORACLE. |
| Perception and primitive source | `matrix-oracle` | Public topology, symmetry, synthon and primitive-coordinate service; `matrix-chem` is its shared engine. |
| SONIC construction | `matrix-smith` | Consumes ORACLE primitives and does not redo perception. |
| Field authoring | `matrix-architect` | Fits, validates and serializes ZAFF fields. |
| Resident field evaluation | `matrix-zaff` | Evaluates immutable ARCHITECT artifacts; does not refit them. |
| Geometry realization and optimization | `matrix-link` | Consumes canonical coordinates and evaluator contracts. |
| QM provider contract | `matrix-qm` | Shared request/result/resource contract and provider selection. |
| Provider formats and launch | provider package | Gaussian, ORCA, Molpro, MRCC, CFOUR, xTB, PySCF and eT each own only their adapter. |
| Sampling and search | `matrix-sentinel` | Selects PES points but does not evaluate them. |
| Dynamics and Monte Carlo | `matrix-mifune` | Consumes evaluator contracts; no second force-field implementation. |
| Anharmonic fields | `matrix-trinity` | Owns normalized anharmonic fields and isotope-specific analysis. |
| Semiexperimental refinement | `matrix-morpheus` | Consumes canonical theoretical and observed data. |

Before adding a new module or script, first query the operation registry. A
new client must call the existing owner. A new implementation is justified
only as a declared backend of the same protocol with equivalence tests.

## Repository and runtime layout

Use one clean checkout per deployment and keep projects and calculations
outside it.

```text
nano-MATRIX checkout/         committed common source
MATRIX virtual environment/   host- and Python-ABI-local installation
MATRIX configuration/         environment.json and program configuration
MATRIX projects/              inputs, runs, outputs, reports, cache and logs
QM operational area/          machine-local external-program jobs and results
```

Recommended variables are illustrative and may point anywhere owned by the
operator:

```bash
export MATRIX_HOME=/absolute/path/to/nano-MATRIX
export MATRIX_VENV=/absolute/path/to/matrix-venv
export MATRIX_CONFIG_DIR=/absolute/path/to/matrix-config
export MATRIX_PROJECTS_DIR=/absolute/path/to/matrix-projects
source "$MATRIX_HOME/scripts/matrix_env.sh"
```

Do not put generated results, virtual environments or external executables in
the source checkout. Do not let a generated shell profile redirect
`MATRIX_HOME` to a different commit during remote execution.

## First installation on each node

The source commit is common; installation is node-local.

1. Install Python 3.11 or newer, Git, a C/C++ compiler and a Fortran compiler.
2. Clone or transfer the reviewed Git history into a clean checkout.
3. Set `MATRIX_HOME`, `MATRIX_VENV`, `MATRIX_CONFIG_DIR` and
   `MATRIX_PROJECTS_DIR` explicitly.
4. Source `scripts/matrix_env.sh` and run `matrix-build`.
5. Run `matrix-run-check` and the native preflight/qualification gates.
6. Configure external programs and remote candidates in the reviewable
   `environment.json` profile.
7. Build native extensions or wheels on that node. Never transfer `.so`,
   `.dylib` or native-tagged wheels from another platform tuple.

macOS also needs the Xcode command-line tools. Strict Fortran reference tests
need Homebrew GCC on Apple Silicon; the Homebrew GCC `bin` directory must be
present in the activated runtime `PATH`. Linux may use the distribution
toolchain or a user-owned environment containing the Python headers.

GUI dependencies and viewers are optional on headless compute nodes. Their
absence must be represented as a missing capability or a documented skip, not
worked around inside scientific code.

## Starting MATRIX

After the first installation, startup loads configuration and observes the
current node; it does not reinstall packages.

```bash
export MATRIX_HOME=/absolute/path/to/nano-MATRIX
export MATRIX_VENV=/absolute/path/to/matrix-venv
export MATRIX_CONFIG_DIR=/absolute/path/to/matrix-config
source "$MATRIX_HOME/scripts/matrix_env.sh"
matrix-set
matrix-run-check
matrix-keymaker --host-snapshot-json
```

Start Keymaker only after the local snapshot identifies the intended checkout
and commit. Refresh remote snapshots explicitly after all remote checkouts have
the same commit:

```bash
matrix-keymaker --project-root /absolute/path/to/project --refresh-hosts
```

Opening Keymaker alone does not qualify remotes. A remote snapshot is usable
only when it is reachable, fresh, clean, on the exact commit and sufficient for
the requested packages, programs, native backends and resources.

## SWITCH and RDKit policy

All ordinary name/SMILES parsing, canonicalization, stereochemistry,
depiction, substructure work and Cartesian seeding enter through SWITCH.
No other package may import RDKit directly.

The two supported policies are:

```bash
export MATRIX_SWITCH_BACKEND_POLICY=strict-switch
export MATRIX_SWITCH_BACKEND_POLICY=allow-rdkit-fallback
```

`strict-switch` is the release and scientific-qualification policy. The normal
interactive policy may allow fallback, but delegation occurs only after
SWITCH raises its typed unsupported-feature error. Invalid input and arbitrary
SWITCH failures never reach RDKit. The fallback records owner, reason, version
and deterministic seed in provenance and emits a warning.

RDKit is optional and pinned by the only owning extra:

```bash
python -m pip install 'matrix-switch[rdkit-fallback]'
```

The current exact fallback dependency is `rdkit==2026.3.5`. A node without it
remains valid for SWITCH-supported inputs. A deployment that promises fallback
must install the exact pin and qualify it; another RDKit version is not an
equivalent deployment.

## Capability-based host routing

Machine identity and SSH transport are separate. MATRIX commands use the
configured logical names `ORACLE` and `MAC-STUDIO`; `environment.json` is the
only source of truth that maps them to the canonical SSH aliases
`oracle.example.invalid` and `mac-studio.example.invalid`. Use `--machine`, not a hostname or a
`user@host` spelling, in operational commands.

At startup, MATRIX observes local OS, architecture, Python ABI, exact Git
commit, checkout cleanliness, importable packages, external programs, native
backends, CPU, memory and accelerators. Enabled remotes publish the same
`matrix.host-capability-snapshot.v1` contract over SSH.

Routing then follows the shared policy:

- interactive and standard requests prefer an eligible local node;
- heavy requests prefer an eligible remote node;
- estimated wall time of at least 300 seconds is heavy;
- accelerator use is heavy;
- use of at least half the local CPU or memory is heavy;
- explicit `local` or `remote` selection is strict;
- automatic heavy work may remain local only when no remote qualifies.

Preferred target names affect ranking only after eligibility. They never imply
an operating system, architecture, program or scientific method. Rejection
reasons are part of the routing artifact.

Remote dispatch stages inputs in an isolated job directory, rewrites the
staged request to local execution on the selected worker, starts the owner
command persistently, records PID/exit/log state and retrieves the complete
result directory. A monitor timeout does not cancel the scientific process.

## Deployment qualification

Qualification is always attached to the current commit and a fresh host
capability snapshot. It verifies the package graph, native extensions, required
external programs and scientific contracts on the target platform. Historical
reports do not establish current availability.

Production real-QM transition-state calculations and the complete 25-case
Baker gate run on MAC-STUDIO. Portable and Linux nodes may run source, package
and portability checks, but the supplied workflow does not dispatch Baker
calculations to them.

## Updating all nodes

Every update is a reviewed Git transition, not a source-directory copy.

1. Stop new scheduling and let active jobs keep their pinned checkout.
2. Verify and record `git status --short` on every checkout. Never erase an
   unreviewed dirty tree.
3. Commit the complete common change on the reviewed branch.
4. Transfer it through the configured Git remote or a checksum-verified Git
   bundle.
5. Fast-forward each clean deployment checkout to the exact commit.
6. Rebuild/reinstall host-local packages and native extensions.
7. Run static gates, focused scientific tests and the complete suite.
8. Generate fresh host snapshots and compare commit, schemas and capabilities.
9. Qualify the required real QM providers on the nodes that advertise them.
10. Re-enable scheduling only after all required nodes pass.

Never synchronize a source tree with `rsync`, copy a virtual environment, or
reuse a wheel built for another OS/architecture/Python ABI. External QM data
and project results are not part of source synchronization.

## Common qualification gates

Run from the intended checkout with its environment active:

```bash
python tools/audit/check_repository_hygiene.py
python tools/audit/check_package_dependencies.py --check
python tools/audit/check_keymaker_boundary.py
python tools/audit/check_rdkit_boundary.py
python tools/maintenance/sync_matrix_versions.py --check
python -m ruff check .
MATRIX_SWITCH_BACKEND_POLICY=strict-switch python -m pytest -q
```

Release qualification additionally requires architecture-local clean-wheel
tests, operation/artifact contract gates, current host snapshots and real
provider qualification for every backend that the deployment promises.
Expected capability skips are recorded explicitly; unavailable required
capabilities are failures, not skips.

## Deployment acceptance checklist

- The operation registry has one owner for every operation.
- Package dependencies are declared and acyclic at import time.
- No host-, user-, path- or molecule-specific runtime branches exist.
- The same clean commit is installed on every participating node.
- Native extensions are built and qualified for each platform tuple.
- Fresh capability snapshots identify the exact commit and required programs.
- Required real-QM providers pass controlled success and failure probes.
- Project results remain outside the source checkout and retain complete
  provenance.

## Document map

- Architecture ownership: `docs/architecture/ADR-0032-SINGLE-OPERATION-OWNERSHIP-AND-PORTABLE-EXECUTION.md`
- ZAFF naming: `docs/architecture/ADR-0033-ZAFF-CANONICAL-NAMING-AND-COMPATIBILITY.md`
- Routing policy: `docs/architecture/ADR-0034-CAPABILITY-BASED-EXECUTION-ROUTING.md`
- Multi-host protocol: `docs/architecture/MATRIX_MULTI_HOST_EXECUTION.md`
- Package registry: `docs/architecture/MATRIX_PACKAGE_CAPABILITY_REGISTRY.md`
- SWITCH contract: `docs/architecture/SWITCH.md`
- Detailed installation notes: `docs/INSTALL_MATRIX.md`
- Release gates: `docs/RELEASE_MATRIX.md`
- Dirty-tree preservation: `docs/WORKTREE_RECONCILIATION.md`

These documents provide detail; this guide owns the operational sequence. Any
future operational change must update this file and its executable contract in
the same reviewed commit.
