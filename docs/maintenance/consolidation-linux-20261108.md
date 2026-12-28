# Consolidation and Oracle Linux verification — 8 November 2026

No push, publication, GitHub request or Actions invocation. The main repository
remains private; standalone repositories remain separate. Repository visibility
was not changed. This pass explicitly authorized scoped local commits and a new
essential-source backup on MAC-STUDIO, not synchronization of production trees.

## Linux results

Host identity was verified over SSH before builds: Oracle, Linux x86_64,
AMD EPYC 7543, CPython 3.11.15. New isolated source copies, fresh installed
environments, public dependency resolution and single-thread numerical limits
were used. No scientific execution/build ran on the laptop. Canonical source
manifests were verified; scientific runtime sources and expectations were not
changed to suppress a failure. Completed build/installation steps were reused.

| Profile | Result | Installed regressions |
| --- | --- | --- |
| LINK | PASS | 12 passed |
| LINK_TS + GUI/CLI | PASS | 115 passed |
| LINK_composite | PASS | 58 passed |
| LINK_FAST | PASS | 11 passed |
| MOUSE | PASS | dependency check, 18 imports, 5 native extensions, 3 examples |

Thus 196/196 LINK regression tests passed, with no skips/errors. Actual TS CLI
and offscreen GUI startup passed. MOUSE water optimization converged in four
accepted steps; its 34 synthetic installer/provenance tests also passed. The
runner's eight synthetic tests and exporter's nine synthetic tests passed locally
without calculations. These results do not certify external electronic programs,
production campaigns, full numerical accuracy or manylinux compliance.

The initial failing TS test was
`test_ts_protocol_is_a_byte_pinned_installed_package_resource`. Oracle's
`/home/enzo` resolves through `/local/scratch/home/enzo`: the assertion compares
an unresolved resource path with a resolved package parent. A separate diagnostic
confirmed the same installed file, containment after resolving both paths, and
the pinned protocol digest. The user explicitly required completing Linux
qualification. The canonical test and its standalone copy now resolve both paths
before checking containment; no scientific expectation, runtime or build source
changed. The old manifest, test and failed evidence remain in a history directory.
The revised export has a new manifest linked to that original digest. All 43
installed wheel payloads were checked byte-for-byte before reusing the prior
isolated environment. Dependency checks, GUI/CLI and all 115 regressions passed
for the revised test suite. No native build or completed calculation was restarted.
Original macOS evidence binds its archived manifest; all runtime bytes remain
identical. Linux evidence binds the new test-only source revision.

## Provenance and retained artifacts

Each LINK repository adds `standalone/qualification-linux-evidence.json`; root
distribution status records the target result independently from macOS. Source
manifests and historical qualification evidence were retained. Component
counts remain 19 / 42 / 23 / 20. TS alone has the explicitly linked test-only
manifest revision described above. The full TS/GUI/CLI bundle and base full dependency
closure follow the user's explicit selections; base LINK is not called minimal.

MOUSE's Linux evidence is in
`qualification/wheels_linux_x86_64_py311_20261108/`. A duplicate packaging
invocation replaced its original wheel ZIP archives after successful tests.
Original qualification records retain the tested hashes. A separate payload
equivalence record verifies every non-RECORD entry in all 19 retained wheels
against the unchanged tested installation, including all native binaries,
metadata, Python and resources. It records retained ZIP/build hashes separately;
no completed calculation was restarted. Original tested archives are not claimed
to remain available. Package sources and the selective baseline are unchanged.

Raw Linux work/evidence remains on Oracle under
`Documents/nano-matrix-qualification/consolidation-linux-20261108`.

## Local commits and preservation

Parent-repository changes are split into canonical ownership/public API,
installed TS resource resolution, standalone export/qualification, and this
consolidation report. MOUSE and the four LINK projects each have a scoped local
commit. Existing calculation/manuscript work and other chats' dirty source files
were neither staged nor reverted in their original repositories. Standalone
exports retain their explicitly selected working-source bytes and provenance.
Original whitespace in frozen upstream payload/data was preserved, not formatted
after qualification; authored wrapper/metadata whitespace checks passed.

A separate new MAC-STUDIO backup contains essential committed source snapshots,
small incremental commit bundles, portable evidence and raw qualification records.
It excludes virtual environments, dependency caches, production checkpoints,
large calculation outputs and complete old Git histories. Individual files and
bundles are limited to 20 MiB. An SHA-256 inventory verifies the transferred copy.
Incremental bundles require their recorded parent commits; the essential source
snapshots can be recovered independently but are not full historical clones.

The backup's `PUBLICATION_PLAN.json` gives exact repository paths, commit IDs,
bundle prerequisites, source/evidence boundaries and missing remote destinations.
No remote state was fetched: configured remotes are local configuration only.
LINK base, TS and composite have no configured origin and need deliberate public
destinations before publication. MOUSE and FAST retain their existing origins.
Future push requires explicit authorization. All five selected Linux targets
now pass their declared installed-contract scopes; broader accuracy/executable
qualification and other platform/Python combinations are not implied.
