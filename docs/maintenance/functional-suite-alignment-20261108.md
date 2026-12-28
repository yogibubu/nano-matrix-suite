# Functional suite alignment — 8 November 2026

Scope: the five authorized findings from the full-suite audit, not a new
scientific-method qualification. Existing concurrent scientific/manuscript work
was preserved. No staging, commit, push, GitHub workflow run or publication.

## Implemented corrections

1. `matrix architect` delegates arguments, errors and return codes to the existing
   `matrix_architect.cli.main`. Top-level help advertises the command; owner
   parsing and scientific execution remain unchanged.
2. SMITH's lazy facade restores 15 names in the existing public contract, including
   five missing attribute mappings. All refer to their original implementations.
   The public inventory retains previous names and records reviewed additions:
   SWITCH 52, ORACLE 359, SMITH 495, APOC 103 and LINK 448. Regression tests check
   object identity as well as membership/counts. Immutable protocol manifests and
   their pinned digests were not changed.
3. Coverage now checks canonical operation ownership and nonblank executor
   metadata for every direct/orchestrator package, and rejects unknown contract
   declarations. It distinguishes 12 panel-contract packages from seven
   owner-only/CLI packages (CLI, SPARKS, MIFUNE, SERAPH, RAMA, CYPHER and NIOBE).
   No unnecessary contracts or GUI windows were added. The new check exposed
   COMPOSITE's nonexistent `composite` panel declaration; that declaration was
   removed, preserving its support role, canonical operation, API and artifacts.
4. TRINITY's contract identifies `matrix-trinity` as owner, alongside its existing
   GF, DVR and VPT2/VCI supporting packages.
5. MOUSE source installs use bundled sources, rather than silently selecting old
   wheels. Explicit offline installation still selects the historical wheel
   release. A portable source baseline and drift checker protect selective
   maintenance of the 18 bundled packages; the wheel builder checks that baseline
   before invoking pip. MOUSE-specific scientific features were retained. LINK
   staging/manuscript projects carry explicit distribution status, not an
   unsupported standalone-release claim. See `docs/standalone_selective_realignment.md`.

## Verification

All execution tests ran in an isolated copy on verified MAC-STUDIO:
`Mac-2.homenet.telecomitalia.it`, model Mac15,14, Mac Studio, Apple M3 Ultra,
Python 3.12.13. The GFN2 extension was built there for that interpreter.

- 92 integrated pytest tests passed: ARCHITECT delegation, full-suite coverage,
  TRINITY metadata, package/operation registries, public API freeze and identity,
  five-tool cleanup, Keymaker protocols, BANE, import isolation, GUI coverage and
  the shell coverage entry point.
- 16 synthetic standalone maintenance/installer tests passed. No pip installation
  or molecular calculation was performed by these tests.
- MOUSE's actual bundled/reference source inventories matched their recorded
  hashes; distribution status passed. The source baseline is about 368 KiB and
  contains hashes/relative paths, not calculation payloads or repository history.
- Tool registry: 432 catalogued files, no issues.
- Ruff on changed main Python files and whitespace checks: passed.

## Boundaries

This does not certify all 42 packages numerically, replace MOUSE engine sources
from main, rebuild public wheels, or establish clean-install parity. Current
MOUSE source release qualification and the extraction/packaging of the LINK
projects remain explicit future work. No large archives were generated. The
remote copy used for tests is temporary, not a synchronized production checkout
or a new backup of the repositories.
