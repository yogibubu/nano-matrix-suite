"""Addition intent retains distant symmetry partners and covariant pi seeds."""
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_oracle.reaction_contacts import reaction_contacts_from_request
from matrix_oracle.capture_electronic_sites import perceive_capture_electronic_sites


def frozen_ethylene_cn():
    fragment = lambda name, atoms: SimpleNamespace(fragment_id=name, atoms=atoms)
    topology = SimpleNamespace(natoms=8, atomic_numbers=(6, 6, 1, 1, 1, 1, 6, 7),
        bonds=((1, 2), (1, 3), (1, 4), (2, 5), (2, 6), (7, 8)),
        fragments=(fragment('alkene', (1, 2, 3, 4, 5, 6)), fragment('radical', (7, 8))),
        topology_hash='frozen-test-graph',
        symmetry_permutations=(tuple(range(1, 9)), (2, 1, 5, 6, 3, 4, 7, 8)))
    contract = SimpleNamespace(primary_topology=topology, reference_geometry_sha256='test-geometry',
        primitive_candidates=(SimpleNamespace(function='R', atoms=(1, 2), candidate_id='CC'),))
    xyz = np.array([[-.67, 0, 0], [.67, 0, 0], [-1.23, .93, 0], [-1.23, -.93, 0],
                    [1.23, .93, 0], [1.23, -.93, 0], [20, 1, 2], [21.16, 1, 2]])
    return contract, xyz


def test_addition_keeps_both_carbons_in_one_symmetry_orbit():
    contract, _ = frozen_ethylene_cn()
    result = reaction_contacts_from_request(contract, dict(kind='trigonal-carbon-addition',
        attacking_fragment_id='radical', attacking_atomic_numbers=[6]))
    assert {c.endpoint_a.identifier for c in result.contacts} == {'1', '2'}
    assert {c.endpoint_b.identifier for c in result.contacts} == {'7'}
    assert len({c.symmetry_orbit_id for c in result.contacts}) == 1
    assert all(c.primitive_candidate_ids == ('CC',) for c in result.contacts)


def test_reject_addition_without_an_eligible_target():
    contract, _ = frozen_ethylene_cn()
    contract.primary_topology.bonds += ((1, 5),)
    with pytest.raises(ValueError, match='no eligible'):
        reaction_contacts_from_request(contract, dict(kind='trigonal-carbon-addition',
            attacking_fragment_id='radical', attacking_atomic_numbers=[6]))


def test_pi_and_radical_seed_directions_transform_with_molecule():
    from scipy.spatial.transform import Rotation
    contract, xyz = frozen_ethylene_cn()
    topology = contract.primary_topology
    rotation = Rotation.from_rotvec([.31, -.22, .17]).as_matrix()
    original = perceive_capture_electronic_sites(topology, xyz, open_fragments=('radical',))
    moved = perceive_capture_electronic_sites(topology, xyz@rotation.T+[2., -3., 1.], open_fragments=('radical',))
    pi = {s.atom: s for s in original if s.kind == 'pi-site'}
    assert set(pi) == {1, 2}
    assert {s.atom for s in original if s.kind == 'unpaired-electron'} == {7}
    for site in original:
        other = next(s for s in moved if (s.atom, s.kind) == (site.atom, site.kind))
        transformed = np.array(site.directions)@rotation.T
        for direction in transformed:
            assert min(np.linalg.norm(direction-d) for d in other.directions) < 1.e-10
