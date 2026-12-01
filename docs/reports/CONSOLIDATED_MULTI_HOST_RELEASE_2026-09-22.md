# Consolidated multi-host release evidence — 2026-09-22

## Scope

This release candidate consolidates the ORACLE, SMITH, LINK, SWITCH, APOC and
EPOC contracts behind KEYMAKER, including the reusable ellipsoidal reaction
field/confinement contract. GitHub publication is deliberately deferred; the
snapshot is transferred directly between the three controlled hosts.

## Build and ownership gates

- The wheelhouse builder stages every project in a temporary source tree and
  does not remove or replace editable native extensions in the checkout.
- APOC, ORACLE and ARCHITECT share the typed
  `matrix.electronic_observable_provenance.v1` contract.
- A complete APOC CM5 or Mayer vector remains APOC-owned. Missing or partial
  vectors are replaced as a whole by the ORACLE electronegativity or Pauling
  fallback; partial-vector mixing remains forbidden.

## Host qualification

| Host | Runtime | Native wheel ABI | Wheels | Result |
|---|---|---|---:|---|
| local | macOS arm64 / CPython 3.12 | local editable validation | 39 | PASS |
| ORACLE | Linux x86_64 / CPython 3.11 | cp311-linux_x86_64 | 39 | PASS |
| MAC-STUDIO | macOS arm64 / CPython 3.12 | cp312-macosx_11_0_arm64 | 39 | PASS |

The native modules `matrix_chem._chem_native`,
`matrix_link._optimizer_native`, `matrix_mifune._mifune_native` and
`matrix_zaff._zaff_native` were imported from each architecture-local
wheel installation. Runtime package parity passed with no package mismatch.
The electronic reference corpus also matched on all hosts: 395 records, 363
complete CM5/Mayer records, SHA-256
`dd683327b6010f34869024c86a90d56f6d4cccec89e83ea06f14ee330faa74d3`.

## Dependency resolution

The base MATRIX/Keymaker installation is compute-complete on both hosts.
AIMNet, OpenMM/OpenMM-ML and PyFock are explicit `matrix-gui` extras rather
than mandatory GUI-shell dependencies. The OpenMM extra requires Python 3.12
or newer and is therefore assigned to MAC-STUDIO. Exact third-party dependency
locks are frozen separately for Linux x86_64/CPython 3.11 and macOS
arm64/CPython 3.12, with their hashes recorded in a common lock manifest.

## Post-consolidation hardening

- KEYMAKER owns a single consolidated release gate covering the full suite,
  wheel build, runtime and scientific parity, native numerical parity, host
  locks, rollback, signed tag verification and SPDX SBOM generation.
- CHEM, LINK, MIFUNE and ZAFF native kernels agree across all three nodes to a
  declared absolute tolerance of `5e-12`; the observed maximum difference was
  `1.39e-17`.
- ORACLE uses an isolated user-level OpenSSH 10.5 verifier, leaving its system
  OpenSSH untouched, and verifies the ED25519 Git tag locally.
- The rollback drill validates the archived dirty ORACLE state, both previous
  checkout heads and a real atomic configuration swap followed by byte-exact
  restoration of the active routing.

## Cutover and rollback

The original ORACLE checkout remains unchanged. Its tracked diff, staged diff,
untracked-file archive, status and checksums are stored under
`~/nano-MATRIX-cutover-archives/20260922T120000-oracle`. Both remote hosts use
an additive clean worktree at `~/nano-MATRIX-consolidated-20260922-v2`; the
local environment routing has a pre-cutover backup at
`~/.config/matrix/environment.json.pre-consolidated-cutover-20260922`.

## Publication policy

The release evidence contains a signed local Git tag, a self-contained Git
bundle, wheel inventories, per-host SHA-256 files, runtime manifests, an SPDX
SBOM and a unified multi-host manifest. No GitHub ref is updated before the
one-week publication hold expires.
