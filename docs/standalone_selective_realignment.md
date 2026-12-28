# Point 5: selective standalone source maintenance

This initial state is superseded by
[`maintenance/standalone-qualification-20261108.md`](maintenance/standalone-qualification-20261108.md).
The later user choices allow full LINK dependencies and the complete TS GUI/CLI
stack. Four source distributions are now extracted and qualified on macOS arm64
/ Python 3.12; publication and all-platform scientific qualification are separate.

The implementation is in MOUSE's existing `tools/` directory, not in a second
MATRIX release builder. No main CLI/core/GUI/API or scientific engine sources
were changed for point 5; the other four points are documented separately.
No software release was built or published.

| Project | Current distribution status | Remaining work |
| --- | --- | --- |
| MOUSE | 18 bundled packages; exact current/reference source inventories and checker; historical wheel release retained | Scientific compatibility review of selected backports, clean installs and rebuilt platform wheels before qualifying current-source freeze |
| link_minimal | Staging specification, no standalone source | Qualify minimal dependency closure and main interfaces, extract reviewed sources, package and validate |
| LINK_TS (software project) | Manuscript/project materials, no standalone package | Select runtime sources, record provenance, package and validate TS/restart behavior |
| LINK_composite | Project scope/benchmark materials, no standalone adapter package | Select adapters and runtime closure, record provenance, package and validate |
| LINK_FAST (manuscript repository) | Manuscript and benchmark scripts, no standalone package | Identify implementation snapshot separately; extraction, packaging and validation if software distribution is intended |

Each project now carries `DISTRIBUTION_STATUS.json` with current-source freeze
qualification explicitly false. The separate LINK_TS manuscript checkout was
inspected and its existing manuscript-only description retained without edits.

MOUSE's `SELECTIVE_SOURCE_RECORD.json` stores relative per-file SHA-256 hashes,
tree digests, both Git HEADs and package-scope dirty indicators. It hashes the
actual selected working trees, not just committed main sources. Historical
`SOURCE_RECORD.json` and `RELEASE_RECORD.json` remain unchanged. It includes
MOUSE-only features and records divergence without claiming compatibility/parity.
See MOUSE's `tools/SOURCE_PROVENANCE.md` for exclusions and the review procedure.

MOUSE's source installer now selects bundled sources even when old wheels are
present. Explicit `--offline` retains historical wheel selection. The existing
wheel builder checks the current local baseline before running pip. This does
not certify old wheels against current sources or qualify a new release.

On verified MAC-STUDIO, in the parent's isolated MOUSE copy:

```sh
python3 -m unittest discover -s tools/tests -v
python3 tools/source_provenance.py check
python3 tools/source_provenance.py check --reference "$REFERENCE_CHECKOUT"
python3 tools/source_provenance.py status
```

Set `REFERENCE_CHECKOUT` to the matching isolated parent source snapshot. A newer
reference is expected to produce drift; review it before replacing the baseline.
The narrow tests use synthetic files and mocked subprocesses, with no numerical
engine imports. They cover inventory changes, local-only features, reference
drift, malformed manifests, symlinks, baseline overwrite prevention, source/wheel
selection, builder preflight and truthful status claims. All 16 passed on
MAC-STUDIO on 8 November 2026 (Mac Studio, Mac15,14, Apple M3 Ultra), in an isolated
copy. The real bundled and reference inventories matched their recorded hashes;
the distribution-status check passed. This is not an engine or clean-install
qualification. Laptop checks were limited to source syntax, real filesystem
hashes, status metadata and diff inspection.

Future backports require an explicit per-path selection, before/after hashes,
dependency/caller review and applicable parent plus MOUSE feature regressions on
verified compute hosts. No blanket package synchronization, archive generation,
staging, commits or pushes are part of this implementation. Packaging/freeze
completion across all five projects is still pending the work listed above.
