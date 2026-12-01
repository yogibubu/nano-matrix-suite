# Five-tool KEYMAKER integration gate

Date: 2026-09-22

Scope: consolidated SWITCH, ORACLE, SMITH, LINK, and APOC routing.  EPOC is an
optional LINK boundary-field artifact provider; ARCHITECT and TRINITY are
explicitly excluded from this route.

## Public access decision

The five scientific packages are registered as `provider`, not `direct`.
KEYMAKER is the public orchestrator.  Existing console entry points remain as
internal/compatibility surfaces for tests, diagnostics, and package-owner
development, but they are not advertised as direct KEYMAKER applications and
cannot issue a consolidated workflow plan.

Every consolidated plan carries `issuer=KEYMAKER`, `access=KEYMAKER_ONLY`, a
canonical route, readiness-contract identities, frozen manifest hashes, and a
plan hash.  A non-KEYMAKER issuer fails closed.

## Versioned contracts

Each tool has exactly one `matrix.keymaker.five-tool-readiness.v1` contract:

- SWITCH owns source normalization and the geometry seed.
- ORACLE consumes that seed and owns perception plus the immutable coordinate
  atlas.
- SMITH consumes ORACLE contracts and owns the typed ONIC/SONIC artifact.
- LINK consumes the typed coordinate artifact and owns evaluation and
  optimization.
- APOC is LINK's exclusive electronic-state service and owns reusable state
  and electronic analysis artifacts.

The contracts and plans have bundled JSON Schemas.  Artifacts are passed as
path/schema/owner/SHA-256 records; dry-run verifies the bytes again.  EPOC
boundary and evaluation artifacts are listed as optional LINK inputs, so the
ellipsoidal reaction field and confinement remain reusable without moving
their science into LINK.

## Recovery and audit

`KeymakerPipeline` now prepares, dry-runs, launches, records failures, resumes,
and audits the consolidated route.  It uses the existing append-only,
hash-chained KEYMAKER provenance ledger.  Plan or source tampering fails before
scientific execution.

The four acceptance route classes are covered: minimum, noncovalent minimum,
TS endpoint-pair, and energy-only backend.  These tests certify orchestration,
immutability, recovery, and provenance; numerical scientific qualification
continues to be supplied by the owner-package suites and frozen backend tests.

## Verification

- Phase D focused and prior-phase regression gate: 117 passed.
- Complete KEYMAKER test family: 366 passed.
- Dependency, release, operation-registry, and package-metadata gate: 22 passed.
- Ruff passed for all new Phase D code and for the complete LINK optimizer.
  A follow-up removed the stale `quadraticized_map` reference from the L-BFGS
  route, and the Phase C cache-flush regression remains covered by its
  executable resume test.
