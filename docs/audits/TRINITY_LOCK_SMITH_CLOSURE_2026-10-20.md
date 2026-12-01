# Closure of the TRINITY/LOCK integration findings

This follow-up resolves the eight findings recorded in
[the initial audit](TRINITY_LOCK_2026-10-20.md), plus the subsequently authorized
intramolecular-contact check. No molecular constants, empirical corrections,
rank tolerances or physical acceptance thresholds were fitted or relaxed.

## Corrections

| Finding | Resolution |
|---|---|
| KEYMAKER button still tested against SONIC wording | The test now checks the public ESALC wording already used by the GUI. |
| CLI XYZ test pinned to eight decimal places | The test reads the produced geometry and checks Cartesian values to 1e-12 Angstrom, independently of output formatting. |
| Multiprocessing launched from `<stdin>` | The audit runs from a real Python script with a guarded main entry point. The original serial/parallel contract check passes without a production workaround. |
| Molecular test pinned to an old atom-pair choice | Assert the exact required hydrogen-bond endpoints frozen by ORACLE, their type and the full 21-dimensional SMITH chart. ORACLE remains the scientific owner of contact selection. |
| Native interfragment chart failed after exhausting dependent candidates | Add reusable numerical prefix checks to the bounded structural search, as described below. Preserve the original final rank/condition gates. |
| Two ring projector checks omitted the current diagnostic signature | Accept the existing `BROWS_OPS` provenance alongside the other projector signatures; retain the irrep multiplicity, rank and export checks. |
| Ring azimuth at a pole was changed to -180 degrees | Preserve the declared zero-amplitude azimuth gauge through hemisphere canonicalization. Clamp a numerically zero polar angle consistently. Signed azimuth/polar definitions now follow the same frozen inversion as their reference values. |
| Additional ORACLE intramolecular-contact check | The input is already recognized as a native transferable-hydrogen domain. Verify that domain, its primitive candidates, absence of duplicate auxiliary hydrogen bonds, and successful SMITH/LINK entry. No ORACLE recognition rule is changed. |

The broader tests also contained assumptions that a complete contact chart must
contain explicit rigid-body pose coordinates, that a particular projector
algorithm label must be used, or that the former number of auxiliary contacts
must remain fixed. Tests now check six relative degrees of freedom for two
nonlinear bodies, preserved intrafragment rank and symmetry quotas, deterministic
construction and agreement with the authoritative ORACLE contract. Cases using
special coordinates after transfer-domain promotion are distinguished from
cases requiring pseudobonds. These are representation checks, not changes to
molecular Hamiltonians.

## General numerical prefix selection

A structural matching certifies possible independence from a sparsity pattern.
It cannot detect cancellation or geometrically dependent Wilson rows with that
same pattern. Previously such prefixes could consume all 512 retained branches
before numerical certification found a valid chart.

For a bounded contact support, SMITH now:

1. Projects the candidate rows against the unchanged chart once per ORACLE
   local-domain sample.
2. Reuses twice-reorthogonalized numerical prefixes while extending each
   indivisible candidate unit.
3. Rejects a dependent prefix before it consumes the retained branch budget.
4. Checks every prescribed sample and retains the existing final complete-chart
   rank and condition audits.

For a sweep over several contacts, prefixes are constrained only by immutable
intrafragment and required rows; other contacts may still change. The existing
local dense-support limits remain in force. A nonlocal support retains the
sparse path and final certification. The search remains resource bounded; it
is not represented as an exhaustive proof of a global optimum.

Independent regressions use structurally matchable but numerically dependent
rows, a branch budget of one, random orthogonal Cartesian changes, and multiple
samples with different dependencies. Separate phase tests evaluate the generated
signed coordinate expressions and compare them with their reported values,
including undefined azimuths at poles.

## Reproduction and evidence

```sh
python tools/audit_trinity_lock.py --smith-integration --report /tmp/closure.json
```

The command checks public exports and source syntax and runs TRINITY, VPT2/VCI,
PDVCI, LOCK, the complete main SMITH/KEYMAKER/CLI test files, contact-support
regressions, and the relevant ORACLE contact/domain tests. The final local
report is `benchmarks/audits/trinity_lock_smith_closure_2026-10-20.json`;
it binds the selected tests and source SHA-256 values. No QC jobs are launched.

The eleven parametrized instances of the original eight cases passed before
the expanded qualification. The authorized ORACLE/contact group passed 43 tests;
the synthetic prefix/phase and adjoining corrected cases passed their focused
checks. Final combined counts are recorded in the report and summarized below.

## Synchronization policy

Synchronize the committed revision to dedicated
`Documents/git/software/nano-MATRIX-lock-rovib-v01` checkouts on Oracle and
Mac Studio using a local Git bundle. Preserve other branches, staged changes
and running calculations. This synchronization does not contact GitHub and
does not change the runtime selected by unrelated existing jobs.

## Final combined qualification

**1,902 passed, 1 skipped, zero failures**, across
140 test modules in 316.35 seconds. Source fingerprints remained
unchanged and were rechecked before staging. The complete main SMITH, KEYMAKER
and CLI suites are included. Ruff checks and `git diff --check` also passed.


## Independent import-order closure

The 1,902-test combined qualification above belongs to commit `f5d55dd06`.
Before remote acceptance, clean Python processes on **both hosts** exposed a
previously hidden SMITH import cycle: `chart_freezing` imported shared constants
from the high-level definition builder, while transition-state conditioning
imported that builder's symmetry function eagerly. Preloading all exports in
the broad audit had masked the cycle.

Shared constants now live in the independent policy module with their original
values and compatibility aliases. Transition-state conditioning resolves the
high-level symmetry builder at call time. Numerical formulas are unchanged.
Four new regressions import each affected service first in its own fresh Python
process. A final targeted qualification passed **79 tests**, including those
imports, SAM/HDC operator checks, minimum/contact/ring cases and actual TS
conditioning routes. Its unchanged-source hashes and selected nodes are in
`benchmarks/audits/smith_import_order_2026-10-20.json`.

The synchronized revision includes this import correction in addition to the
combined scientific qualification. Remote acceptance requires a native LOCK
build, fresh imports and the focused numerical tests to succeed on each host.
