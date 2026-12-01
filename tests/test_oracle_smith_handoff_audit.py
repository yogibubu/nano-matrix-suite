"""Repeated handoff, frozen pose reuse, and malformed ownership/CSR guards."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_chem import FragmentMembership, read_enriched_xyz
from matrix_oracle import sonic_contract_builder as builder
from matrix_smith.contracts import GICForgeContractError
from matrix_smith.oracle_contract_consumer import (
    _validate_candidate_ownership, _validated_supplied_row, _primitive_from_candidate,
)


def test_contact_extension_is_idempotent_and_preserves_first_owner(tmp_path):
    from tests.test_matrix_smith_oracle_contract_consumer import _strict_fixture
    path, contract = _strict_fixture(tmp_path)
    first = contract.auxiliary_contacts[0]
    second = replace(first, contact_id="C002", primitive_candidate_ids=())
    contract = replace(contract, auxiliary_contacts=(first, second))
    item = SimpleNamespace(pseudobond_policy="REQUIRED", endpoint_a=("ATOM", "2"),
                           endpoint_b=("ATOM", "4"))
    reverse = SimpleNamespace(pseudobond_policy="REQUIRED", endpoint_a=("ATOM", "4"),
                              endpoint_b=("ATOM", "2"))
    atlas = SimpleNamespace(bodies=(), interactions=(item, item, reverse))
    coords = np.asarray(read_enriched_xyz(path).coordinates_angstrom)
    result = builder.extend_contact_primitive_pool(contract, atlas, coords)
    assert len(result.primitive_candidates) > len(contract.primitive_candidates)
    assert result.auxiliary_contacts[1] == second
    claimed = result.auxiliary_contacts[0].primitive_candidate_ids
    assert len(claimed) == len(set(claimed))
    assert set(claimed) == {p.candidate_id for p in result.primitive_candidates}
    assert builder.extend_contact_primitive_pool(result, atlas, coords) == result


def test_pose_reference_anchors_are_built_once_per_pool(monkeypatch):
    xyz = np.vstack([np.array([[0.,0.,0.], [.95,0.,0.], [-.2,.9,.1]]) + [4*i,0.,0.]
                     for i in range(4)])
    fragments = tuple(FragmentMembership(f"F{i}", tuple(range(3*i+1,3*i+4))) for i in range(4))
    original = builder.fragment_frame_anchor_atoms
    calls = []
    def counted(coords, atoms):
        calls.append(tuple(atoms))
        return original(coords, atoms)
    monkeypatch.setattr(builder, "fragment_frame_anchor_atoms", counted)
    candidates = builder._fragment_pose_candidates(xyz, fragments, candidate_offset=0,
        symmetry_permutations=(tuple(range(1,13)),))
    assert candidates
    assert sorted(calls) == sorted(f.atoms for f in fragments)
    assert len({p.candidate_id for p in candidates}) == len(candidates)


def test_multiple_multicenter_claims_fail_closed():
    contract = SimpleNamespace(
        multicenter_domains=(SimpleNamespace(domain_id="D1", primitive_candidate_ids=("P1",)),
                             SimpleNamespace(domain_id="D2", primitive_candidate_ids=("P1",))),
        auxiliary_contacts=(), structural_sites=(), primitive_candidates=())
    with pytest.raises(GICForgeContractError, match="multiple domains"):
        _validate_candidate_ownership(contract)


@pytest.mark.parametrize("sparse", [False, True])
def test_wilson_width_matches_geometry_even_if_entries_match(tmp_path, sparse):
    from tests.test_matrix_smith_oracle_contract_consumer import _strict_fixture
    path, contract = _strict_fixture(tmp_path)
    coords = np.asarray(read_enriched_xyz(path).coordinates_angstrom)
    candidate = contract.primitive_candidates[0]
    if sparse:
        row = candidate.analytic_wilson_row
        indices = tuple(i for i,v in enumerate(row) if v)
        candidate = replace(candidate, analytic_wilson_row=(), analytic_wilson_indices=indices,
                            analytic_wilson_values=tuple(row[i] for i in indices),
                            wilson_column_count=coords.size)
    primitive = _primitive_from_candidate(candidate)
    _validated_supplied_row(candidate, primitive, coords)
    malformed = replace(candidate, wilson_column_count=coords.size+3)
    with pytest.raises(GICForgeContractError, match="column count"):
        _validated_supplied_row(malformed, primitive, coords)
