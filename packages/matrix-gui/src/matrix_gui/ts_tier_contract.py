"""Canonical schemas and completion states for TS exploration tiers."""

from __future__ import annotations

from collections.abc import Mapping


TIER0 = 0
TIER1 = 1
TIER2 = 2
TIER3 = 3
TS_EXPLORATION_TIERS = (TIER0, TIER1, TIER2, TIER3)

TS_GUESS_ENERGY_SCAN_RESULT_SCHEMA = "matrix.keymaker.ts_guess_energy_scan_result.v1"
TS_GUESS_RELAXED_SCAN_RESULT_SCHEMA = "matrix.keymaker.ts_guess_relaxed_scan_result.v1"
TS_GUESS_FREEZING_STRING_RESULT_SCHEMA = (
    "matrix.keymaker.ts_guess_freezing_string_result.v1"
)
TS_GUESS_COMPLETE_STRING_RESULT_SCHEMA = (
    "matrix.keymaker.ts_guess_complete_string_result.v1"
)

TIER0_COMPLETE_STATUS = "READY_FOR_STANDARD_EXPLOITATION"
TIER1_COMPLETE_STATUS = "TIER1_COMPLETE"
TIER2_COMPLETE_STATUS = "TIER2_COMPLETE_BRACKETED_MAXIMUM"
TIER3_BRACKETED_COMPLETE_STATUS = "TIER3_COMPLETE_BRACKETED_MAXIMUM"
TIER3_MULTISTEP_COMPLETE_STATUS = "TIER3_COMPLETE_MULTISTEP_STRING"
TIER3_COMPLETE_STATUSES = frozenset(
    {TIER3_BRACKETED_COMPLETE_STATUS, TIER3_MULTISTEP_COMPLETE_STATUS}
)

TS_TIER_RESULT_SCHEMAS: Mapping[int, str] = {
    TIER0: TS_GUESS_ENERGY_SCAN_RESULT_SCHEMA,
    TIER1: TS_GUESS_RELAXED_SCAN_RESULT_SCHEMA,
    TIER2: TS_GUESS_FREEZING_STRING_RESULT_SCHEMA,
    TIER3: TS_GUESS_COMPLETE_STRING_RESULT_SCHEMA,
}
TS_TIER_COMPLETE_STATUSES: Mapping[int, frozenset[str]] = {
    TIER0: frozenset({TIER0_COMPLETE_STATUS}),
    TIER1: frozenset({TIER1_COMPLETE_STATUS}),
    TIER2: frozenset({TIER2_COMPLETE_STATUS}),
    TIER3: TIER3_COMPLETE_STATUSES,
}
_TIER_BY_RESULT_SCHEMA = {
    schema: tier for tier, schema in TS_TIER_RESULT_SCHEMAS.items()
}


def transition_state_tier_for_result_schema(schema: str) -> int | None:
    """Return the unique tier owning a scientific result schema."""

    return _TIER_BY_RESULT_SCHEMA.get(str(schema))


def transition_state_tier_is_complete(tier: int, status: str) -> bool:
    """Apply the same completion rule in execution, audit, and Keymaker."""

    try:
        accepted = TS_TIER_COMPLETE_STATUSES[int(tier)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"unsupported transition-state exploration tier: {tier}") from exc
    return str(status) in accepted


__all__ = [
    "TIER0",
    "TIER0_COMPLETE_STATUS",
    "TIER1",
    "TIER1_COMPLETE_STATUS",
    "TIER2",
    "TIER2_COMPLETE_STATUS",
    "TIER3",
    "TIER3_BRACKETED_COMPLETE_STATUS",
    "TIER3_COMPLETE_STATUSES",
    "TIER3_MULTISTEP_COMPLETE_STATUS",
    "TS_EXPLORATION_TIERS",
    "TS_GUESS_COMPLETE_STRING_RESULT_SCHEMA",
    "TS_GUESS_ENERGY_SCAN_RESULT_SCHEMA",
    "TS_GUESS_FREEZING_STRING_RESULT_SCHEMA",
    "TS_GUESS_RELAXED_SCAN_RESULT_SCHEMA",
    "TS_TIER_COMPLETE_STATUSES",
    "TS_TIER_RESULT_SCHEMAS",
    "transition_state_tier_for_result_schema",
    "transition_state_tier_is_complete",
]
