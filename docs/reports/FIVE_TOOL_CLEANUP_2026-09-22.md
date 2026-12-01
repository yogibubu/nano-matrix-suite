# Five-tool cleanup and performance gate

Date: 2026-09-22

Scope: ORACLE, SMITH, LINK, SWITCH, APOC.  This report records Phase C of the
consolidation plan; it does not redefine scientific policies or frozen method
manifests.

## Changes

- SWITCH exposes the same public API through lazy package attributes.  Its CLI
  imports only the implementation required by the selected command.
- ORACLE caches the canonical JSON encoding of the coordinate-atlas and
  chemical-perception policy manifests, while returning a fresh dictionary to
  every caller so mutations cannot poison the cache.
- LINK flushes its batched dense-optimizer evaluation cache before a successful
  return.  A resumed run therefore reuses persisted points instead of repeating
  calculator work.
- The unreferenced `oracle_babel` compatibility alias was removed.
- Existing SMITH selector and cache tests and APOC ownership/invariant tests are
  retained as consolidation gates; no second selector or state cache was added.

## Measurements and gates

- Median SWITCH package import: 0.00147 s (7 fresh Python processes).
- Median forced load of the complete SWITCH public surface: 0.40594 s.
- The lazy import therefore avoids about 99.6% of full-surface import time for
  consumers that only need the package boundary.
- Focused regression gate: 116 passed, 1 warning.
- The LINK resume gate verifies both a larger cache-hit count and zero new
  calculator calls on the second invocation.
- Ruff passed for all new/rewritten Phase C files.  The follow-up consolidation
  removed a stale dense/quadraticized-route reference from the L-BFGS path, so
  the complete `matrix_link.optimizer` module now also passes Ruff.

## Ownership result

The cleanup preserves the frozen ownership map: ORACLE owns scientific policy,
SMITH owns coordinate selection, LINK owns execution and optimizer caching,
SWITCH owns molecular input/graph services, and APOC owns reusable electronic
state.  No policy decisions were moved into KEYMAKER in this phase.
