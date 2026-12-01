# ADR-0007: Post-SMITH Analysis Pipeline

Date: 2026-06-26

## Status

Superseded in part by the current package ownership map

## Context

After ORACLE import and ORACLE molecular perception, SMITH constructs the
frozen SONIC coordinate model for the molecule. Several workflows can then
start:

- TRINITY GF/PED and vibrational analysis from a Cartesian Hessian;
- rotational analysis and optional SEFit/MORPHEUS;
- thermochemistry;
- TRINITY anharmonic workflows such as QFF, VPT2 and VCI;
- future LINK PES fitting and external energy/gradient optimization.

Many of these workflows need data from quantum-mechanical program outputs.
Those outputs must be read through ORACLE adapters, not separately by each
tool.

## Decision

SMITH is the first post-perception coordinate producer. It writes frozen `#GIC`
and optional `#SYCART` sections containing SONIC and symmetry-Cartesian
coordinate contracts. Downstream tools consume those sections and the shared QM
adapters.

`matrix-gaussian` owns Gaussian file-format I/O:

- Gaussian input writing from enriched XYZ plus `#GIC`;
- Gaussian log/FCHK/QFF/Hessian adapters as they are migrated;
- normalized data models for downstream tools.

The user-facing SMITH workflow may request Gaussian input, but the actual
file serialization is delegated to `matrix-gaussian` to avoid duplicate
Gaussian writers.

Initial command:

```bash
matrix smith gaussian-input molecule.xyzin job.gjf \
  --route "#p b3lyp/def2svp opt freq"
```

Downstream ownership:

- `matrix-gf`: TRINITY harmonic module; consumes frozen `#GIC` plus Cartesian
  Hessian data.
- `matrix-dvr`: TRINITY large-amplitude module; consumes scan/grid data and
  SONIC block diagnostics.
- `matrix-vpt2-vci`: TRINITY anharmonic module; consumes normalized
  QFF/anharmonic force-field data.
- `matrix-trinity`: owns molecular vibrational and anharmonic field services.
  SMITH owns primitive definitions, while `matrix-gf` owns Wilson GF and
  Cartesian-to-primitive harmonic transformations.
- `matrix-morpheus`: consumes rotational data, corrections and frozen
  coordinate models for SEFit.
- `matrix-thermo`: consumes normalized frequencies, rotational constants and
  electronic energies.
- `matrix-qm`: owns `#CARTESIAN_HESSIAN`, `#NORMAL_MODES` and `#QFF` as the
  shared handoff sections between QM adapters and scientific tools.

## Consequences

- No downstream package reads Gaussian text directly when an ORACLE adapter
  exists.
- SMITH can produce Gaussian input as a workflow operation without owning a
  private Gaussian writer.
- Cartesian Hessian, normal-mode, QFF, rotational, thermochemical and
  anharmonic data should be promoted to schema-controlled ORACLE sections
  before use by scientific tools.
