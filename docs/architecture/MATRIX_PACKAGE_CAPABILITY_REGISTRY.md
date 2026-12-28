# MATRIX package and capability registry

## Purpose

Keymaker must orchestrate the complete MATRIX suite without equating a Python
package, a graphical window and an executable installed on one machine. The
canonical static inventory is therefore
`matrix_core.package_registry.PACKAGE_CAPABILITIES`. It covers all 43
installable components and records:

- the package/import identity and architectural layer;
- the Keymaker integration mode and stable capability identifiers;
- CLI and Python execution surfaces;
- tool, input-artifact and output-artifact contracts;
- external programs and optional native backends;
- supported operating systems, architectures and portable fallbacks.

The serialized contract is `matrix.package-capability-registry.v1`; its JSON
Schema is distributed by `matrix-core` as
`schemas/package-capability-registry-v1.schema.json`.

## Keymaker integration modes

| Mode | Meaning |
| --- | --- |
| `orchestrator` | Entry point that plans or dispatches work to other packages. |
| `direct` | User-facing scientific service that Keymaker may invoke directly. |
| `provider` | Runtime implementation selected to satisfy a requested capability. |
| `support` | Shared contract or infrastructure consumed by orchestrators and services. |

A package does not need its own desktop window to be orchestratable. Keymaker
can route a package through its CLI, Python API, provider contract or a parent
scientific window. The GUI registry remains a presentation concern.

## Complete suite inventory

| Package | Layer | Role | Mode | External program keys |
| --- | --- | --- | --- | --- |
| `matrix-core` | platform | infrastructure | `support` | — |
| `matrix-numerics` | platform | numerical-runtime | `support` | — |
| `matrix-engines` | platform | execution-runtime | `support` | — |
| `matrix-cli` | platform | command-orchestrator | `orchestrator` | — |
| `matrix-gui` | platform | keymaker-orchestrator | `orchestrator` | — |
| `matrix-switch` | input | structure-seeding | `direct` | — |
| `matrix-chem` | input | perception-engine | `support` | — |
| `matrix-oracle` | input | perception-service | `direct` | — |
| `matrix-apoc` | input | electronic-analysis | `direct` | — |
| `matrix-fragments` | input | fragment-service | `direct` | — |
| `matrix-qm` | QM | QM contract | `support` | — |
| `matrix-gfn2` | QM | resident semiempirical runtime | `provider` | — |
| `matrix-composite` | QM | composite-method orchestration | `support` | — |
| `matrix-gaussian` | QM | QM provider | `provider` | `gdv`, `g16` |
| `matrix-molpro` | QM | QM provider | `provider` | `molpro` |
| `matrix-mrcc` | QM | QM provider | `provider` | `mrcc` |
| `matrix-orca` | QM | QM provider | `provider` | `orca` |
| `matrix-cfour` | QM | QM provider | `provider` | `cfour` |
| `matrix-xtb` | QM | QM provider | `provider` | `xtb` |
| `matrix-pyscf` | QM | QM provider | `provider` | `pyscf` |
| `matrix-et` | QM | QM provider | `provider` | `et` |
| `matrix-smith` | coordinates | coordinate-authoring | `direct` | — |
| `matrix-architect` | coordinates | field-authoring | `direct` | — |
| `matrix-zaff` | coordinates | resident-field-runtime | `provider` | — |
| `matrix-epoc` | coordinates | boundary-field-runtime | `provider` | — |
| `matrix-link` | coordinates | realization-and-optimization | `direct` | — |
| `matrix-sentinel` | exploration | sampling-service | `direct` | — |
| `matrix-mifune` | exploration | molecular-dynamics | `direct` | — |
| `matrix-seraph` | exploration | solvent-environment | `direct` | — |
| `matrix-rama` | exploration | reaction-path-ensemble | `direct` | — |
| `matrix-cypher` | exploration | ensemble-analysis | `direct` | — |
| `matrix-niobe` | inspection | inspection-exploration | `direct` | — |
| `matrix-gf` | observables | harmonic-analysis | `direct` | — |
| `matrix-trinity` | observables | anharmonic-field | `direct` | — |
| `matrix-dvr` | observables | large-amplitude-solver | `direct` | — |
| `matrix-vpt2-vci` | observables | anharmonic-solver | `direct` | — |
| `matrix-rovib` | observables | rovibrational-analysis | `direct` | — |
| `matrix-thermo` | observables | thermochemistry | `direct` | — |
| `matrix-kinetics` | observables | kinetics | `direct` | — |
| `matrix-morpheus` | observables | semiexperimental-refinement | `direct` | — |
| `matrix-neo` | exploration | equilibrium-geometry-refinement | `support` | — |
| `matrix-sparks` | observables | continuum-response | `direct` | — |

The detailed capability, command, API and artifact lists are intentionally not
duplicated in prose: query the versioned registry so documentation and
orchestration cannot drift independently.

## Static contract and runtime qualification

The registry describes what the shared source tree can provide. Runtime
capabilities combine that contract with `environment.json`:

1. `local_installed` says whether the package import is present locally.
2. `local_ready` additionally requires an enabled and discoverable external
   executable for a QM provider.
3. `remote_machines` contains configured candidate nodes whose declared
   `engines` match the provider program keys.

A remote match is a scheduling candidate, not a successful health check.
Keymaker now qualifies candidates with `matrix.host-capability-snapshot.v1`:
the snapshot must be fresh, clean, on the same MATRIX commit, consistent with
that node's declared OS/architecture/Python ABI contract and sufficient for
the request's packages, capabilities, programs, native backends, platform and
resources. Remote ABIs do not have to equal the Keymaker workstation ABI. In
particular, ORACLE is a Linux node and MAC-STUDIO is macOS ARM64, but the
actual capability snapshot—not the host name—is authoritative. The complete
policy is in `MATRIX_MULTI_HOST_EXECUTION.md`.

All packages declare Linux/macOS and x86_64/ARM64 source support with a
portable fallback. Native extensions and external executables remain
architecture-local and must never be copied between the two machines.

## Public inspection and drift gates

```bash
matrix-keymaker --list-packages
matrix-keymaker --package-registry-json
matrix-gui --package-registry=text
matrix-gui --package-registry=json
matrix-gui --coverage-report
matrix-keymaker --host-snapshot-json
```

The coverage gate verifies package-registry integrity, package ownership of
every tool contract, known external program keys, artifact producers, workflow
routes and desktop assets. Tests also compare the registry with every
`packages/*/pyproject.toml` and resolve every declared Python API.

## Ownership invariants

- `matrix-architect` authors, fits, validates and serializes ZAFF fields.
- `matrix-zaff` is the dependency-light resident E/E+G/E+G+H provider.
- `matrix-epoc` exclusively owns ellipsoidal reaction-field and confinement
  formulas; KEYMAKER supplies its versioned requests.
- QM adapters are eight explicit providers behind the `matrix-qm` contract:
  Gaussian, Molpro, MRCC, ORCA, CFOUR, xTB, PySCF and eT.
- `matrix-mifune` owns molecular dynamics and consumes an evaluator contract;
  its MC/MD algorithms are outside the package-registry implementation.

| `matrix-turbomole` | electronic-structure | external-provider | `provider` | turbomole |
