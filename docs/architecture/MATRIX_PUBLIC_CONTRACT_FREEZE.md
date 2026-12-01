# MATRIX public-contract freeze

Baseline: `6571ede` (2026-07-13). This inventory is the no-behavior-change
boundary for the GUI refactor. Removing or repurposing an entry requires a
separate compatibility decision and regression coverage.

## Canonical scientific ownership

| Tool | Responsibility | Canonical owned xyzin sections | Current compatibility implementation |
| --- | --- | --- | --- |
| ORACLE | import, continuous perception, topology, rings, symmetry, atomic descriptors, synthons, canonical PIC/B source and posterior geometry corrections | `SOURCE`, `BASIC`, `SYMMETRY`, `TOPOLOGY`, `SYNTHONS`, `PRIMITIVES`, `ACCURACY_LADDER_REFINEMENT` | import command still exposed as `matrix link preprocess`; the old PIC-field command is an ARCHITECT compatibility adapter |
| SMITH | SONIC construction and human-readable diagnostics, coordinate-motion visualization, fragment coordinates, pseudo-bonds, SYCART and Gaussian coordinate export | `GIC`, `SYCART`, `SONIC_SEMANTIC` | `matrix smith`, with `gicforge` and `smith` aliases |
| SENTINEL | sequential, genetic and Monte Carlo PES point selection | external strategy checkpoint | `matrix-sentinel`; LINK--SENTINEL v1 wire contract |
| LINK | minimum/TS/partial optimization, coordinate realization, E/G/H evaluation and SENTINEL exchange | `LINK` | implementation and public API are in `matrix-link` |
| MORPHEUS | isotopologue data and semiexperimental structural refinement | `ISOTOPOLOGUES`, `MORPHEUS` | `matrix semiexp` |
| TRINITY | harmonic GF/PED, molecular anharmonic-field construction, DVR, VPT2 and VCI | `GF_PED`, `DVR`, `VPT2_VCI` | direct QM/QFF input or alternative ARCHITECT/ZAFF field source |
| ARCHITECT | PIC/local-SONIC model selection, coupling selection, ZAFF construction and analytic E/G/H runtime | versioned external artifacts, not an owned `xyzin` section | `architect build`, `architect validate`, `architect evaluate`; consumed by LINK/SENTINEL |

The suite shell is **MATRIX Desktop**. ORACLE is a scientific tool and no
longer names or owns the suite-level GUI.

## Frozen command families

The following public command families remain callable during the refactor:

- project and contracts: `init`, `validate`, `contracts`, `help`, `manuals`;
- ORACLE/import: `link preprocess`, `topology`, `fragments`;
- SMITH: `smith`, `gicforge`, `smith`;
- ARCHITECT: `architect build`, `architect inspect`, `architect zoom`,
  `architect validate`, `architect evaluate`;
- SENTINEL: `sentinel run`;
- LINK: `link preprocess`, `link driver-run`, `link optimize`; compatibility family `trinity`;
- MORPHEUS: `semiexp`, `semiexp-benchmark`, `multistructure-*`;
- TRINITY: `gf`, `dvr`, `vpt2-vci`;
- normalized QM adapters: `gaussian`, `molpro`, `orca`, `mrcc`, `cfour`, `qm`;
- spectroscopy and thermochemistry: `rovib`, `thermo`, `properties`;
- desktop: `gui` and the `matrix-gui` entry point.

CLI flags are still tested by the existing parser and end-to-end test suite.
The GUI must call the same service contracts and must not create a second
scientific implementation.

## Frozen xyzin behavior

- A tool may append or replace only sections that it owns.
- All unrelated sections must be preserved byte-for-byte where the sectioned
  writer permits it.
- `xyzin` remains the canonical exchange object between tool windows.
- Legacy section names remain readable until an explicit migration writes both
  the canonical and compatibility forms.
- Every GUI-launched process writes a run directory, log and
  `oracle.run.v1`/MATRIX manifest through `matrix-core`.

## Minimal reference examples

- ORACLE: `tests/fixtures/test_molecules/molecules/cubane.inp` exercises
  degenerate symmetry, topology and rings.
- SMITH: the cubane golden corpus exercises symmetry-adapted SONICs; standalone
  examples live under `packages/matrix-smith/examples` where available.
- LINK: the frozen LINK-SENTINEL v1.0 contract, collaborator kit and water PES
  example live under `docs/specifications`, `tools/link_sentinel_v1` and
  `packages/matrix-link/examples/link_sentinel`.
- MORPHEUS: `packages/matrix-morpheus/examples/semiexp/water`.
- TRINITY: GF, DVR and VPT2/VCI package examples and their existing tests.

These examples are regression inputs, not GUI-specific formats.

## Frozen inter-tool artifacts

The executable registry in `matrix_core.tool_contracts` is the machine-readable
source of truth for these handoffs:

- ORACLE produces `matrix.xyz.primitives.v2` and
  `oracle.xyz.accuracy_ladder_refinement.v1`;
- SMITH consumes the ORACLE primitive source and produces
  `oracle.gic.definition.v1` plus `matrix.smith.sonic_diagnostics.v2`;
- ARCHITECT consumes the ORACLE source and optional local SMITH definition,
  then produces `matrix.zaff.force_field.v1`,
  `matrix.architect.evaluation.v1` and
  `matrix.architect.derivative_validation.v1`;
- LINK consumes the SMITH and ZAFF artifacts and owns the
  `matrix.link.sentinel.*.v1` request, response and restart exchange;
- SENTINEL owns sampling policy; LINK owns realization, E/G/H and optimization;
  TRINITY consumes frozen SONIC definitions and evaluated points to construct
  and use molecular anharmonic fields. ARCHITECT/ZAFF is an alternative field
  evaluator, not the owner of the resulting TRINITY QFF.

Tests assert these owners and artifact edges. A compatibility package or CLI
alias may expose another tool's service, but it does not acquire scientific
ownership from that alias.
