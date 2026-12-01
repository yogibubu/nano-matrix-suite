# MATRIX repository tools

These utilities support development and reproducible campaigns. They are not a
second public MATRIX command surface and must call the canonical owner APIs
defined in ADR-0032.

| Directory | Responsibility | Side-effect policy |
|---|---|---|
| `audit/` | checks, validation and host/backend qualification | read-only unless an explicit repair command says otherwise |
| `benchmarks/` | performance and frozen workflow measurements | writes only to an explicit output directory |
| `build/` | datasets, manifests, releases and derived artifacts | explicit destination; deterministic and resumable where applicable |
| `campaigns/` | local/remote calculations and monitors | dry-run or planning by default for external work |
| `maintenance/` | bootstrap, cleanup and version synchronization | destructive modes require an explicit flag |
| `zaff/` | ZAFF acquisition, fitting and analysis | follows the same explicit-output and remote-execution rules |
| `link_sentinel_v1/` | frozen protocol compatibility kit | internal layout remains versioned and stable |

`matrix_run.py` remains at the root because MATRIX Core uses it as the stable
source-tree fallback. Shared text/JSON contracts also remain at the root.

The inventory is `tools/tool_registry.json` (schema v2). Its `tools` map
contains one entry for every Python, shell, JavaScript and extensionless launcher
under `tools/` and `scripts/`. Entries identify purpose, family, responsibility
and lifecycle status. Package imports inform responsibility; `repository/<family>`
identifies repository-owned orchestration. This metadata is not a certification
that every scientific workflow has been executed.

The lifecycle states are `maintained`, `compatibility`, `campaign-history`,
`development` and `review`. Unclassified campaigns and scripts remain `review`
until individually assessed. Golden-fixture regeneration is maintained tooling.
The 2026-11-08 review decisions for the initial 45 pending scripts are recorded
in `docs/maintenance/tools-review-20261108.md`.

Saved corrected-lite and fundamental retry campaigns share
`campaigns/run_model_retries.py` and `campaigns/model_retry_presets.json`.
The canonical command plans by default; `--apply` executes using the existing
Keymaker gateway with four backend workers. Legacy retry commands select their
original preset and execution behavior. Lock names, selectors, project labels
and status-file schemas remain stable.

Compatibility
wrappers are listed there explicitly; for example,
`scripts/link_optimizer_benchmark.py` forwards to the canonical benchmark in
`tools/benchmarks/`. The registry check is read-only and runs with:

```bash
./scripts/reference-python tools/audit/check_tool_registry.py
```

For source-tree import audits, run:

```bash
./scripts/reference-python tools/audit/check_matrix_import_isolation.py \
  --expected-root "$PWD" --source-root "$PWD"
```

The launcher replaces inherited `PYTHONPATH` with this checkout's sources.
The clean-install audit in CI independently verifies installed wheel origins.
Source-import verification and focused regression tests also run in CI.

SPARKS and related Tiresia development scripts are catalogued under an explicit
development scope. Syntax, documentation and duplicate checks still cover them;
they are not merged into other tools. The standalone builder and template are
included in this scope.

Campaigns and retry/recovery utilities explicitly listed as
`historical_entrypoints` in the registry are retained for reproducibility but
are not part of the stable tool surface.

`check_repository_hygiene.py` delegates tool validation to
`check_tool_registry.py`, which is the single implementation of catalog,
syntax, documentation, duplicate and compatibility checks. New or removed
scripts require a matching catalog update. Duplicate checks span both roots,
excluding empty files and Python package markers.

The cleanup utility `maintenance/clean_matrix_generated.py` preserves `tmp/`
as user content. It may select known cache subdirectories within it, but never
selects the whole directory merely because it is named `tmp`.
Use `--caches-only` to preserve native binaries and build directories. The
default is a report; `--apply` quarantines and `--delete` permanently removes
the selection after rechecking Git ownership. These two modes are mutually
exclusive. Neither mode selects scientific checkpoints or manuscript outputs.
Generated-file cleanup, stale JSON cache cleanup and synchronization-bundle
retention share the Git-index reader in `clean_matrix_generated.py`; their
different retention policies remain explicit in their own commands.

Python utilities are importable by their categorized module name, for example
`tools.audit.check_package_dependencies`. Direct script paths remain valid and
all categorized scripts resolve the repository root from their fixed location
under `tools/<family>/`.

New utilities must have one responsibility, identify the package API they call,
declare side effects in the module docstring and belong to exactly one family.
Scientific algorithms and host-specific behavior are forbidden here.

`audit/verify_compute_checkout.py` qualifies a commit on an explicitly identified
compute host. It creates a private snapshot and native build under a new output
directory and holds a host-wide per-user lock through the checks. Invoke it only
on an authorized remote compute host; identity and linker settings are explicit
arguments. See `docs/maintenance/compute-verification-20261120.md` for the command,
coverage behavior, patch manifests and evidence format.
