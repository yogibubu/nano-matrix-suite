# MATRIX 0.1.0rc8 integrated release candidate

MATRIX 0.1.0rc8 is a coherent 37-package release candidate. Keymaker remains
the suite orchestrator and is deployed from the same checkout, virtual
environment, configuration and commit as every MATRIX component.

## Scientific corrections

- SMITH ring-coordinate closure is rank-driven and molecule-independent. The
  historical azulene SALC regression is resolved without replacing its
  scientific reference assignment.
- ORACLE, SMITH, LINK, ARCHITECT and Keymaker exchange versioned state,
  checkpoint and artifact contracts rather than implicit process state.
- Hessian and PED validation checks dimensions, finite values, mode
  completeness and Cartesian/SONIC frequency consistency.

## Runtime and orchestration

- The package capability registry covers all 37 installable components,
  including RAMA and NIOBE, independently of the smaller desktop-window set.
- Program, host and resource discovery is centralized in capability snapshots;
  Keymaker offers only qualified package/program/machine combinations.
- Project lifecycle operations use explicit reproducibility, preservation and
  cleanup contracts.
- Keymaker recovery validates request/result integrity, preserves recoverable
  remote interruptions, reports incomplete retrievals and supports selected
  Python prefixes without an `activate` script.
- QM providers share controlled-failure and normalized-result surfaces across
  Gaussian/GDV, ORCA, xTB, Molpro, MRCC, PySCF, eT and CFOUR.

## Packaging and qualification

- Every component version is synchronized with the root `VERSION` value.
- The release-manifest builder records the exact Git commit, suite version,
  package count and SHA-256 of every component manifest, and rejects version
  drift or duplicate distributions.
- All package imports are declared; required dependencies and eager imports are
  acyclic. SMITH owns the primitive/topology/B-matrix/SONIC kernel and TRINITY
  consumes it through a one-way compatibility boundary.
- Linux x86_64 and macOS arm64 qualification uses clean detached worktrees,
  isolated Python environments, native-extension loading, reference parity
  tests and checksummed artifacts.

The formal tag is created only after the final release commit passes local,
GitHub Actions and qualified multi-host gates.
