# nano-MATRIX tool and repository audit — 2026-10-17

## Scope

This audit covers the package inventory, declared and imported dependencies,
developer utilities, generated files, local scientific calculations and public
compatibility names in the `feature/lock-rovib-v01` checkout. It distinguishes
reproducible build products from primary scientific evidence and does not
delete uncommitted calculations.

## Result after repair

- 44 source packages have independent `pyproject.toml` metadata.
- The dependency graph has 328 declared internal edges, no undeclared imported
  edge, no declared cycle and no eager import cycle.
- All tracked Python utilities parse and have module documentation.
- Every tracked Python utility under `tools/` belongs to a declared family;
  only `matrix_run.py` remains at the root as the documented source-tree
  launcher.
- Repository hygiene and the TURBOMOLE adapter tests pass.
- The `matrix-turbomole` adapter is now a wheel-buildable package and is
  declared by LINK's backend extra, GUI and the complete CLI installation.
- TRINITY now declares its actual ORACLE dependency.

The CI hygiene gate now verifies package metadata, tool classification and
module documentation. The dependency baseline also freezes the complete
package-name inventory, so a package can no longer disappear silently while
the edge-only checks still pass.

## Filesystem cleanup

The repository maintenance utility identified 175 allow-listed generated
directories. They contained Python caches, Ruff/Pytest caches, editable-install
metadata and rebuildable package/native build directories. All were checked
against tracked Git content and moved, rather than deleted, to:

`../MATRIX-generated-quarantine-20261017T182539.094212Z`

The quarantine contains 75 MiB and can be removed after the next clean build,
or restored if a local binary is unexpectedly needed.

Raw LOCK/ORACLE point-job directories are now explicitly ignored while their
tracked manifests, reduced surfaces, reference xyzin files and qualification
reports remain visible. This removes 324 reproducible point directories from
ordinary Git status without deleting approximately 199 MiB of local QM data.

## Utility layout repairs

Five corpus construction/import utilities were moved from the root of
`tools/` to `tools/build/`. Their only documented invocation was updated.
Three small benchmark/qualification scripts were converted from import-time
execution to explicit `main()` functions, and five undocumented modules gained
module descriptions.

Fifteen Python research utilities formerly mixed into `scripts/` were moved to
their `tools/analysis`, `audit`, `benchmarks`, `build`, `examples` or
`qualification` owner family. Their repository-root discovery, documentation,
tests and CI invocations were updated. The six files left under `scripts/`
are stable shell launchers, environment setup files or remote entry points.

## Names that must not be removed mechanically

- `WMS-Rot` remains the intentionally reduced browser implementation and a
  compatibility/input format. LOCK is the complete desktop and production
  rovibrational implementation.
- ESALC is now the public name in the SMITH CLI, Keymaker and tool registry.
  The CLI also accepts the former name and maps ESALC to the stable `SONIC`
  identifier in v1 artifacts. Frozen schemas, file names, Python symbols and
  historical reports retain `sonic` so existing projects remain reproducible.
- `TRINITY` remains the owner of harmonic and anharmonic vibrational services
  and is an active package, not a legacy LOCK name.

## Preserved work and release boundaries

1. The checkout still contains eight modified tracked LOCK/manuscript files and
   seven untracked reduced results or manuscript sources from active scientific
   work. They were neither altered nor hidden by this audit.
2. The six remaining `scripts/` files are operational entry points. Their
   paths form part of local or remote launch contracts and should remain stable.
3. Direct-checkout utilities bootstrap local package sources with `sys.path`.
   This is required by the documented `python tools/...` interface and is not
   installed-package behavior. New user commands belong in package entry points;
   these checkout runners remain intentionally self-contained.
4. The frozen host lock manifest is an immutable qualification snapshot for
   `nano-MATRIX-consolidated-20260922-v2`. Rewriting it from this development
   checkout would falsify its hashes. The release workflow must generate a new
   snapshot only after the current packages are installed on both target hosts.
5. The single TODO in the vendored WMS-Rot engine concerns symmetric-top
   behavior. Vendor compatibility code should only change with a dedicated
   numerical regression.

## Reproducible checks

```bash
python tools/audit/check_package_dependencies.py --check
python tools/audit/check_repository_hygiene.py
python -m build --wheel packages/matrix-turbomole
pytest -q tests/test_turbomole_backend.py
tools/maintenance/clean_matrix_artifacts.sh
```
