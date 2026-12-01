# Release-candidate working-tree audit

Date: 2026-09-22

## Baseline

- Repository: `nano-MATRIX`
- Branch: `main`
- Consolidated HEAD before the final report commit: `864860475`
- Remote: `origin` points to GitHub but is known to be behind the two working
  machines; it is not used as the consolidation baseline.
- The authorized consolidation was recorded in semantic local commits.  No
  GitHub push was performed.

## Working-tree classes

### Consolidation candidate

The release-candidate change set comprises the EPOC package and compatibility
facades, APOC electronic-state ownership, ORACLE policy caches, lazy SWITCH,
LINK state facades/cache durability/L-BFGS cleanup, the five-tool KEYMAKER
contract and schemas, registry metadata, frozen manifests, consolidation
reports, and their focused tests.

Several tracked files already contained local work before consolidation and
were subsequently touched by the EPOC or five-tool integration.  They are
therefore overlap files and must be reviewed as complete diffs rather than
blindly attributed to one session.  The principal overlap areas are CLI LINK
routing, LINK scan/Hessian code, GUI owner engines, package metadata, release
documentation, and dependency baselines.

### Runtime artifacts: do not version

- `.runs/`: 5.7 GB and 13,431 files, consisting of reproducible calculation
  directories, point results, checkpoints, caches, Gaussian inputs, and
  diagnostics.  Nothing was deleted.  `/.runs/` is now explicitly ignored so
  it cannot enter the release candidate accidentally.

### Separate source excluded from this release candidate

- `subrepos/matrix-reaction-network/`: 508 KB, 41 files, an untracked nested
  source tree with no resolved commit (`HEAD` is unborn).  It is not part of
  the five-tool consolidation and remains untouched.
- The two LINK analysis scripts, SONIC Hessian-plan regression and packaged
  `may-cc-pVTZ-HC` Gaussian basis were reviewed, tested and included in the
  scientific/protocol commits.

### Release-candidate documentation and tests

The files under `config/consolidation/`, the three `FIVE_TOOL_*` reports, the
five-tool KEYMAKER contract/schemas, `packages/matrix-epoc/`, and the focused
APOC/LINK/EPOC/five-tool tests are intentional new consolidation files.

## Multi-host reconciliation

- Local consolidated checkout: `864860475` before the final report commit.
- ORACLE active checkout: `658ea59db`, with a dirty working tree.  Its unique
  explicit-basis-file guard was incorporated locally and covered by a focused
  KEYMAKER regression; its remaining relevant working-tree content is already
  present or superseded locally.
- MAC-STUDIO active checkout: clean at `62fe3993b`.
- The three checkouts do not share the same current Git object.  Their active
  branches are therefore not reset or overwritten.  The consolidated commit
  and tag must be distributed as a bundle/reference before either runtime root
  is switched.

## Freeze rule

The release tag identifies the clean consolidated local tree.  ORACLE's dirty
checkout must be archived before cutover, and neither remote active checkout
may be replaced by a destructive reset.
