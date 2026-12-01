# nano-MATRIX RC1 — release freeze

Date: 2026-08-14  
Canonical branch: `release/nano-MATRIX-rc1`  
Canonical code tree before this manifest: `f5700ced35c8e44f350f90af8efcf1afb3525b82`

## Scope

This is the single validated release line for the local checkout, ORACLE and
MAC-STUDIO. The stable tag and `main` remain preserved as rollback references;
no GitHub `main` push is part of this freeze.

## Checkout identity

| Host | Branch | HEAD commit | Tree |
|---|---|---|---|
| Local | `release/nano-MATRIX-rc1` | `9635cf75` | `f5700ced35c8e44f350f90af8efcf1afb3525b82` |
| ORACLE | `release/nano-MATRIX-rc1` | `ad1dc12f` | `f5700ced35c8e44f350f90af8efcf1afb3525b82` |
| MAC-STUDIO | `release/nano-MATRIX-rc1` | `a37c59a9` | `f5700ced35c8e44f350f90af8efcf1afb3525b82` |

The commit IDs differ because the release commits were transferred with Git
format-patch/am; the complete source trees are identical, as verified by the
common tree hash above.

## Validation

- Local: 2570 passed.
- ORACLE: 2568 passed, 1 skipped.
- MAC-STUDIO: 2565 passed, 5 skipped.
- Targeted basis, JSON-contract and Keymaker tests: 82 passed.
- Ruff and `git diff --check`: clean.
- `matrix-zaff`: imported from the canonical checkout on all three hosts.
- ORACLE graphical runtime prerequisites: `libGL.so.1` and `libEGL.so.1` available.

## Preserved artifacts

Test-generated `state/` directories were moved, not deleted, to:

- `/example/local-workspace/Documents/MATRIX-archives/release-nano-MATRIX-rc1-20260814/local-state/`
- `/example/compute-workspace/MATRIX-archives/release-nano-MATRIX-rc1-20260814/oracle-state/`
- `/example/local-workspace/MATRIX-archives/release-nano-MATRIX-rc1-20260814/mac-studio-state/`

These archives remain outside the repository for later review or deletion.
