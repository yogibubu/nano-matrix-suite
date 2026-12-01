# Repository Layout

This file is the operational map for the MATRIX repository.

## Root Policy

The repository root contains only launchers, freeze scripts, git metadata, and
the top-level README. New implementation files should not be added at root.

## Runtime Code

- `packages/matrix-core/src/matrix_core/`: CLI, manifests, workspace handling,
  common errors and shared sectioned-xyz helpers.
- `packages/matrix-chem/src/matrix_chem/`: chemistry primitives, topology and
  preprocessing services used by all tools.
- `packages/matrix-smith/src/matrix_smith/`: frozen GIC definition,
  symmetry adaptation and reusable B-matrix evaluation.
- `packages/matrix-gf/src/matrix_gf/`: harmonic Cartesian-Hessian/GIC-B/GF/PED
  package, physically separated from VPT2/VCI.
- `packages/matrix-vpt2-vci/src/matrix_vpt2_vci/`: normal-mode anharmonic QFF,
  VPT2, VCI and Davidson services.
- `packages/matrix-dvr/src/matrix_dvr/`: scan/grid to DVR workflow services.
- `packages/matrix-sentinel/src/matrix_sentinel/`: sequential, genetic and
  Monte Carlo PES point-selection strategies and restart state.
- `packages/matrix-cypher/src/matrix_cypher/`: shared scalable trajectory
  analysis, structural descriptors and phase-space ensemble reduction.
- `packages/matrix-trinity/src/matrix_trinity/`: molecular harmonic and
  anharmonic-field facade.
- `packages/matrix-morpheus/src/matrix_morpheus/`: semiexperimental refinement
  and SEfit workflows.
- `packages/matrix-oracle/src/matrix_oracle/`: GUI controllers and views.
- `packages/matrix-architect/src/matrix_architect/`: force-field models,
  construction contracts and analytic E/G/H runtime used by LINK/SENTINEL.
- `engines/fortran/`: active Fortran backends. GICForge lives in
  `engines/fortran/gicforge`; DVR lives in `engines/fortran/dvr`; independent
  source kernels for harmonic GF, normal-mode VPT2/VCI and Davidson live in
  `engines/fortran/vpt2_vci`.
- `engines/puckering_dvr/`: vendored Python backend for mass-weighted path DVR
  analysis from completed Gaussian scan/path logs.

## Generated And Local Files

- `working/`: GUI/runtime work area. Ignored by git.
- `projects/`: local data libraries. Ignored by git.
- `archives/freezes/`: local freeze archives and checksums. Ignored by git.
- `engines/fortran/*/build/`: compiler logs and build intermediates. Ignored by git.

## Documentation

- `docs/architecture/PACKAGE_ARCHITECTURE.md`: package boundaries and workflow
  data flow.
- `docs/architecture/SMITH_GIC_METHOD.md`: GIC construction, reduction,
  symmetrization and Python/Fortran parity notes.
- `docs/reports/`: larger reports and TeX artifacts.

## Fortran Build Policy

Fortran sources are kept in fixed-form Fortran-compatible style. Build scripts
should use `-std=legacy` and suppress compiler deprecation noise from historical
constructs, while still failing on real compilation/link errors.

`engines/fortran/gicforge/compile_reference` is the canonical GICForge build command.
It updates:

- `engines/fortran/gicforge/build/gicforge_reference`

`engines/fortran/dvr/compile_MAC` is the canonical Fortran DVR build command. It updates:

- `engines/fortran/dvr/build/path_dvr`
- `bin/path_dvr.x`

`engines/fortran/vpt2_vci/compile_check` verifies the independent GF/VCI/Davidson
source kernels. It updates:

- `engines/fortran/vpt2_vci/build/gf_core.o`
- `engines/fortran/vpt2_vci/build/vci_core.o`
- `engines/fortran/vpt2_vci/build/vpt2_core.o`
- `engines/fortran/vpt2_vci/build/davidson_core.o`
