from __future__ import annotations

import pytest

from matrix_gui.ts_tier_contract import (
    TS_EXPLORATION_TIERS,
    TS_TIER_COMPLETE_STATUSES,
    TS_TIER_RESULT_SCHEMAS,
    transition_state_tier_for_result_schema,
    transition_state_tier_is_complete,
)


def test_transition_state_tiers_have_unique_result_and_completion_contracts():
    assert tuple(TS_TIER_RESULT_SCHEMAS) == TS_EXPLORATION_TIERS
    assert tuple(TS_TIER_COMPLETE_STATUSES) == TS_EXPLORATION_TIERS
    assert len(set(TS_TIER_RESULT_SCHEMAS.values())) == len(TS_EXPLORATION_TIERS)
    for tier, schema in TS_TIER_RESULT_SCHEMAS.items():
        assert transition_state_tier_for_result_schema(schema) == tier
        assert TS_TIER_COMPLETE_STATUSES[tier]
        for status in TS_TIER_COMPLETE_STATUSES[tier]:
            assert transition_state_tier_is_complete(tier, status)


def test_transition_state_tier_contract_fails_closed():
    assert transition_state_tier_for_result_schema("unknown") is None
    assert not transition_state_tier_is_complete(0, "TIER1_COMPLETE")
    with pytest.raises(ValueError, match="unsupported transition-state exploration tier"):
        transition_state_tier_is_complete(4, "COMPLETE")
