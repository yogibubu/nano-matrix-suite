# Standalone qualification — 8 November 2026

No staging, commits, pushes, publication, GitHub Actions or release archives.
Scientific execution/native builds ran only on verified MAC-STUDIO: Mac15,14,
Apple M3 Ultra, CPython 3.12.13. Laptop work was limited to source inspection,
extraction/transfers and synthetic filesystem/packaging checks.

## MOUSE

Built 18 components plus `mouse-platform`: 19 internal wheels, about 5.6 MiB.
Fresh installation, dependency consistency, 18 module imports and five native
extensions passed without private source-path or system-site access. The three
examples passed: ground-state ALPB/Hessian, compact TDA derivatives, and
ORACLE–SMITH–LINK water optimization (four accepted steps). All 33 synthetic
maintenance/installer/attestation tests passed.

The builder now binds successful builds and source/tool hashes to wheel hashes;
the qualifier checks that record and actual Python/resource payloads, rejecting
old same-version wheels. Public source builds remain portable, without private
hostname restrictions. Only the qualification target is Mac Studio / Python 3.12.

Local artifacts: MOUSE's `dist/wheels-macos-arm64-cp312-20261108/`.
Portable evidence/instructions:
`qualification/wheels_macos_arm64_py312_20261108/`.
Historical records and the old offline wheel directory remain unchanged. The
new internal wheels do not bundle public third-party dependencies for offline use.

## LINK extractions

The user explicitly selected full dependencies instead of the former minimal
exclusions, and the full GUI/CLI stack for multistage TS discovery.

| Profile | Repository / source directory | Components | Installed regressions |
| --- | --- | ---: | ---: |
| LINK | `software/link_minimal/standalone` | 19 | 12 passed |
| Full TS + GUI/CLI | `software/LINK_TS/standalone` | 42 | 115 passed |
| Electronic composite | `software/LINK_composite/standalone` | 23 | 58 passed |
| FAST current runtime | `manuscripts/LINK_FAST/standalone` | 20 | 11 passed |

All 196 regressions passed, with zero failures/errors/skips. Typed API identity
checks passed for every profile; TS also passed actual MATRIX CLI help and
canonical offscreen GUI startup. Tests used fresh installed environments,
Python `-I`, no parent source-path `conftest.py`, and only selected data fixtures.
The nine synthetic exporter tests and four runner tests also passed.

The shared builder produced 42 component wheels and four thin profile wheels,
about 15 MiB total. Shared wheels require byte-identical component sources across
profiles; wheel Python/resource payloads are checked. Third-party dependencies
come from the public index. Profile APIs alias canonical owners, not new algorithms.

Each `source-manifest.json` identifies exact working-copy bytes, including dirty
sources; its Git HEAD is context only. Export-time qualification flags are not
rewritten. Later `qualification-evidence.json` binds the exact source-manifest
hash, selected wheel hashes and successful per-profile steps. Root distribution
status uses v2 for the additive `standalone/` layout; manuscripts/data are preserved.

## Installed-only defects fixed

All seven TS phase modules now resolve one installed protocol resource instead
of private-checkout `docs/` paths: endpoint audits/optimization, relaxed scan,
exploitation, freezing and complete strings. Its bytes match the original
scientific document, SHA-256:

`ddf11936f72c269884619c80a9b84da05a360601a40f891864563f3b9ee251fc`

The digest is pinned and missing/tampered content fails closed. The original
document and immutable Keymaker manifests were not changed; authorization and
checkpoint/input integrity checks were not weakened. Installed regressions cover
preparation/continuation and verify every TS phase uses the same resolver.

FAST also includes ARCHITECT for its registered native GFN-FF calculator owner,
rather than stubbing the owner or dropping the failing registry test. This does
not complete the prospective manuscript-specific FF/MM benchmark definitions.

## Evidence, cleanup and scope

Use a dedicated fresh environment for each standalone: MOUSE and current LINK
retain module names/version labels but may contain different source branches.
Do not co-install them or infer parity from versions; use source/wheel hashes.

Raw records remain on MAC-STUDIO under
`Documents/mouse-wheel-qualification-20261108.qWFe5p` and
`Documents/nano-matrix-qualification/link-20261108.KwQDsF`.
LINK/base and composite use their own successful steps in qualification1;
FAST uses qualification2; final TS uses qualification3. Failed/superseded steps
are not relabelled as passes. Portable per-profile evidence excludes private paths.

Disposable venvs, build stages/caches and superseded source copies are removed
after success. Source exports, wheel artifacts, logs/XML, evidence and small
computed example results are retained. User checkpoints, calculations, papers,
data and production checkouts were neither cleaned nor synchronized.

This is macOS arm64 / Python 3.12 installed-contract qualification, not an
all-method accuracy certificate, real electronic multistage campaign, external
executable certification, Linux/other-Python validation or manuscript benchmark
reproduction. Publication remains suspended.
