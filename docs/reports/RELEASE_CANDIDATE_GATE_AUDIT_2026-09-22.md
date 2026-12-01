# Release-candidate gate audit

Date: 2026-09-22

## Result

- `python -m ruff check .`: pass (the initial 52 findings were classified and
  resolved without suppressing source-tree errors; the nested experimental
  `subrepos/` tree is explicitly outside the root lint boundary).
- `git diff --check`: pass.
- Release metadata, wheelhouse closure, package size and repository-hygiene
  gate: 32 tests pass.
- Full local suite after typed ownership, explicit-basis reconciliation and
  native-extension restoration: 4,708 passed, 3 deselected and 5 warnings in
  693.31 seconds.

The full-suite result improved first from 4,664 passed / 41 failed to 4,669
passed / 36 failed after the mechanical release-candidate corrections, then to
4,693 passed / 12 failed after the scientific-coordinate consolidation, and
4,706 passed / 1 failed after KEYMAKER/workflow and frozen-protocol
reconciliation, then to 4,707 passed / 0 failed after making the electronic-
observable ownership contract explicit, and finally to 4,708 passed / 0 failed
after freezing explicit basis-file preservation.

## Mechanical corrections completed

- Preserved the historical `matrix_smith.definition` import surface with
  explicit compatibility aliases while keeping the module below its 3,200-line
  architecture ceiling.
- Added `matrix-epoc` to the SMITH, MORPHEUS and ORACLE GUI wheelhouse closures.
- Excluded the ignored `.runs/` calculation tree from source-text hygiene scans;
  the generated data remain untouched locally.
- Added the repository test extra and resolved all root Ruff findings.  Public
  compatibility imports removed by automatic lint cleanup were restored and
  verified.

## Scientific-coordinate consolidation completed

- Restored certified-chart tangent completion for ring and external SOOP pools,
  including exact symmetry-complement completion and preservation of the
  original chemical family for promoted coordinates.
- Kept covalent stretch ownership alongside multicentre-domain semantics for
  shared-hydrogen primitives.
- Decoupled physical torsional periodicity from the numerical choice of local
  principal or continued chart.
- Made the optional LINK local compliance preconditioner fail open, with an
  explicit audit record, for operator-only SONIC Hessians.
- Restored the frozen xTB-normal geometry-seed convergence norm.
- Removed the tetracoordinate ring-centre angle branch and retained the
  better-conditioned endocyclic/exocyclic out-of-plane partition.  The LCB26
  uridine chart condition improves from approximately 697 to approximately 44.
- Regenerated only the affected azulene and pyrene SALC entries with the
  repository's deterministic golden-generation tool.  The snapshot test and
  the complete targeted scientific battery pass.
- Updated two Gaussian scan expectations to include the already-required
  `Pop=CM5` APOC population contract, and expressed Baker/LCB conditioning
  assertions against the canonical production ceiling.

Targeted verification: 61 passed.  Full-suite improvement attributable to this
block: 24 additional passes and no scientific-coordinate failures remaining.

## KEYMAKER/workflow consolidation completed

- KEYMAKER now marks direct SONIC LINK runs as requiring the frozen ORACLE
  point-group contract.  External evaluators therefore undergo the same
  fail-closed symmetry assertion and emit the same certified runtime manifest
  as packaged backends; both H2/DINFH workflows pass without weakening final
  validation.
- The workflow audit now recognizes all 15 registered recipes.  The two
  deliberate additions are ONIOM QM/MM and QM1/QM2 layered optimization, and
  both have deterministic intent-routing coverage.  The ONIOM keyword set was
  made specific enough to outrank generic geometry optimization.
- The end-to-end golden workflow was advanced to the deterministic energy of
  the current persistent, linear-scaling ZAFF charge-response runtime.  All
  other frozen stage values remain unchanged.

Non-regression verification: 48 passed.  A focused rerun of the 12 failures
reported by the preceding full suite now gives 5 passed and 7 failed.  The
PPCS2 PNO-MOLPRO menu failure is caused by the same frozen protocol digest as
three direct composite-protocol tests, so it remains grouped with protocol
reconciliation rather than being bypassed in KEYMAKER.

## Protocol/configuration reconciliation completed

- Repinned the five composite manifests intentionally changed by the frozen
  AVTZ auxiliary-basis update.  The content-addressed fail-closed boundary is
  retained; every current digest matches its packaged JSON byte-for-byte.
- Validated the complete PL2/PPCS2 library and KEYMAKER PNO-MOLPRO menu path,
  including the `aug-cc-pVTZ/JKFIT` context required by the may-cc-pVTZ
  protocols.
- Advanced the exact QM capability registry from 2.1.2 to 2.1.3 and synchronized
  code, payload and JSON schema on the approved `pyfock` backend addition.
- Preserved the resident TBLite `max-iter=1000` robustness setting and updated
  its strict test double to verify both `verbosity=0` and the SCC limit.

Focused non-regression verification: 84 passed.  Full-suite verification:
4,706 passed, 1 failed, 3 deselected and 7 warnings.

## Electronic-observable ownership reconciliation completed

- APOC owns every explicitly supplied, complete full-molecule CM5 charge
  vector, including a valid all-zero vector.  Its ownership no longer depends
  on whether a complete Mayer bond-order vector is also available.
- ORACLE owns the electronegativity charge fallback only when no complete
  explicit charge vector is available.  Likewise, ORACLE owns the Pauling
  bond-order fallback only when no complete explicit bond-order vector is
  available.
- Complete CM5 and Mayer observables are selected independently.  Cross-
  observable combinations such as APOC CM5 plus ORACLE Pauling, or ORACLE
  electronegativity plus APOC Mayer, are valid and recorded explicitly.
- Mixing within one observable remains forbidden: an incomplete charge or bond-
  order vector is discarded as a whole in favor of that observable's ORACLE
  fallback.
- The ZAFF seed metadata now reports the realized ownership consistently in
  `charge_model`, `charge_source`, `bond_order_source` and
  `electronic_observable_level`.
- Ownership is represented by the typed `ElectronicObservableOwner` contract
  and serialized independently from the human-readable source label.  CM5 and
  Mayer classification therefore no longer depends on substring matching.

Focused ownership verification: 3 passed.  Full-suite verification: 4,707
passed, 3 deselected and 7 warnings in 671.94 seconds.

## Post-gate hardening completed

- Ordinary consumers and benchmarks now import EPOC and APOC from their
  canonical packages.  Compatibility facades remain covered by dedicated
  warning assertions only.
- KEYMAKER preserves an explicitly selected basis file, resolves it to an
  absolute path and fails closed when it does not exist.
- The final full suite passes 4,708 tests with no failures or skips.  The two
  remaining internal deprecation warnings observed during that run were then
  removed by import-only changes; the focused compatibility battery passes 28
  tests with `DeprecationWarning` promoted to an error.

## Release interpretation

Lint, whitespace, package metadata, release closure, repository hygiene and the
complete scientific suite are green.  The independent built-artifact
installation test is also green.  This audited source state is therefore a
viable canonical baseline.  The consolidation is recorded as semantic local
commits; no GitHub push is required for this audit.
