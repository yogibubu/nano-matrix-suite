"""Compact complement policy, explicit precedence and legacy hash stability."""
from dataclasses import asdict, replace
import hashlib
import json
from types import SimpleNamespace

import pytest

from matrix_chem.coordinate_atlas_contract import (
    AtlasFragmentPairLookup, OracleCoordinateAtlasError,
    coordinate_atlas_payload_sha256, oracle_coordinate_atlas_contract_from_dict,
    oracle_coordinate_atlas_contract_to_dict, validate_oracle_coordinate_atlas_contract,
)
from tests.test_matrix_oracle_coordinate_atlas_contract import _minimum_contract


def test_explicit_contact_precedes_implicit_pose_only_default():
    atlas = replace(_minimum_contract(), implicit_unclassified_fragments=("F001", "F002", "F003"))
    lookup = AtlasFragmentPairLookup(atlas)
    assert lookup.for_pair("F002", "F001") == atlas.interactions
    decision, = lookup.for_pair("F003", "F001")
    assert decision.fragment_ids == ("F001", "F003")
    assert decision.coordinate_role == "OBSERVABLE_ONLY"
    assert decision.pseudobond_policy == "FORBIDDEN"
    assert decision.primitive_candidate_ids == ()
    assert len(atlas.interactions) == 1
    for pair in (("F001", "F001"), ("F001", "unknown")):
        with pytest.raises(OracleCoordinateAtlasError, match="distinct known"):
            lookup.for_pair(*pair)


def test_legacy_payload_roundtrip_and_hash_are_unchanged():
    legacy = _minimum_contract()
    payload = asdict(legacy)
    payload.pop("implicit_unclassified_fragments")
    expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    loaded = oracle_coordinate_atlas_contract_from_dict(payload)
    assert loaded == legacy
    assert "implicit_unclassified_fragments" not in oracle_coordinate_atlas_contract_to_dict(loaded)
    assert coordinate_atlas_payload_sha256(loaded) == expected
    assert AtlasFragmentPairLookup(loaded).for_pair("F001", "F002") == legacy.interactions


def test_compact_roundtrip_and_linear_payload_size():
    sizes = []
    for n in (1000, 2000):
        atlas = replace(_minimum_contract(), implicit_unclassified_fragments=tuple(f"F{i:03d}" for i in range(1,n+1)))
        encoded = json.dumps(oracle_coordinate_atlas_contract_to_dict(atlas))
        restored = oracle_coordinate_atlas_contract_from_dict(json.loads(encoded))
        assert restored == atlas
        assert len(restored.interactions) == 1
        assert len(AtlasFragmentPairLookup(restored).explicit) == 1
        sizes.append(len(encoded))
    assert sizes[1] < 2.2*sizes[0]


@pytest.mark.parametrize("members", [("F001", "F001"), ("F001",), ("F001", "F002", ""), (1, 2)])
def test_invalid_implicit_domains_rejected(members):
    with pytest.raises(OracleCoordinateAtlasError):
        validate_oracle_coordinate_atlas_contract(replace(_minimum_contract(), implicit_unclassified_fragments=members))


def test_builder_does_not_enumerate_missing_pairs():
    from matrix_oracle.coordinate_atlas import _minimum_interaction_decisions
    class NoPairEnumeration:
        def __iter__(self):
            raise AssertionError("unclassified pairs must not be enumerated")
    decisions, index = _minimum_interaction_decisions(SimpleNamespace(
        auxiliary_contacts=(), primary_topology=SimpleNamespace(fragments=NoPairEnumeration())))
    assert decisions == ()
    assert index == {}


def test_legacy_explicit_unclassified_decision_is_not_replaced():
    base = _minimum_contract()
    compact = replace(base, implicit_unclassified_fragments=("F001", "F002", "F003"))
    default, = AtlasFragmentPairLookup(compact).for_pair("F001", "F003")
    explicit = replace(default, decision_id="D0002")
    legacy = replace(base, interactions=base.interactions+(explicit,))
    restored = oracle_coordinate_atlas_contract_from_dict(oracle_coordinate_atlas_contract_to_dict(legacy))
    assert restored == legacy
    assert AtlasFragmentPairLookup(restored).for_pair("F001", "F003") == (explicit,)
    assert AtlasFragmentPairLookup(restored).for_pair("F002", "F003") == ()


def test_smith_rejects_stale_implicit_fragment_domain(tmp_path):
    from pathlib import Path
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
    from matrix_fragments import write_fragment_build_section
    from matrix_oracle import write_oracle_sonic_contract_from_xyzin
    from matrix_smith import build_gic_definition_from_oracle_contract
    from matrix_smith.contracts import GICForgeContractError
    from matrix_chem.coordinate_atlas_contract import (
        read_oracle_coordinate_atlas_contract, write_oracle_coordinate_atlas_contract,
    )
    source = Path(__file__).resolve().parents[1]/"packages/matrix-oracle/src/matrix_oracle/data/examples/water_dimer.xyz"
    target = tmp_path/"water.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    write_oracle_sonic_contract_from_xyzin(target)
    atlas = read_oracle_coordinate_atlas_contract(target)
    stale = replace(atlas, implicit_unclassified_fragments=atlas.implicit_unclassified_fragments+("GHOST",))
    write_oracle_coordinate_atlas_contract(target, stale)
    with pytest.raises(GICForgeContractError, match="implicit atlas fragment domain"):
        build_gic_definition_from_oracle_contract(target)
