"""Reaction completeness, disjoint geometry and correlated flux reduction."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from matrix_chem import FragmentMembership, PrimaryTopology, PrimitiveCandidate, primary_topology_hash
from matrix_oracle.reaction_contacts import hydrogen_abstraction_contacts, OracleReactionContacts, ReactionContact
from matrix_kinetics import ContactDomainPartition, CanonicalVRC, PivotFacet, RigidFragment


def _contract(donor_z=6):
    numbers = (donor_z, 1, 1, 8, 1)
    groups = (FragmentMembership('donor', (1, 2, 3)), FragmentMembership('radical', (4, 5)))
    bonds = ((1, 2), (1, 3), (4, 5))
    topology = PrimaryTopology(5, numbers, bonds, (), groups,
        primary_topology_hash(numbers, bonds, (), groups), 0,
        ((1, 2, 3, 4, 5), (1, 3, 2, 4, 5)))
    primitives = tuple(PrimitiveCandidate('P'+str(i), 'R', b, 0, (), (),
        'STRETCH', 'ANGSTROM', 'PRIMARY_TOPOLOGY', 'PRIMARY_TOPOLOGY', 'frozen test')
        for i, b in enumerate(bonds))
    return SimpleNamespace(primary_topology=topology, primitive_candidates=primitives,
        reference_geometry_sha256='frozen-reference')


@pytest.mark.parametrize('donor_z', [6, 7, 8, 16])
def test_abstraction_reuses_graph_and_symmetry_for_different_donor_families(donor_z):
    result = hydrogen_abstraction_contacts(_contract(donor_z),
        abstractor_fragment_id='radical', abstractor_atomic_numbers=[8],
        donor_channels={donor_z: 'XH'})
    assert {(c.endpoint_a.identifier, c.endpoint_b.identifier) for c in result.contacts} == {('2', '4'), ('3', '4')}
    assert len({c.symmetry_orbit_id for c in result.contacts}) == 1
    assert all(c.channel_id == 'XH' and c.primitive_candidate_ids for c in result.contacts)


def test_abstraction_rejects_missing_primitive_and_missing_reaction_center():
    contract = _contract()
    with pytest.raises(ValueError, match='no sites'):
        hydrogen_abstraction_contacts(contract, abstractor_fragment_id='radical',
            abstractor_atomic_numbers=[9], donor_channels={6: 'CH'})
    contract.primitive_candidates = ()
    with pytest.raises(ValueError, match='frozen ORACLE primitive'):
        hydrogen_abstraction_contacts(contract, abstractor_fragment_id='radical',
            abstractor_atomic_numbers=[8], donor_channels={6: 'CH'})


def test_hydrogen_molecule_donor_retains_both_equivalent_hydrogens():
    numbers = (1, 1, 8, 1)
    groups = (FragmentMembership('donor', (1, 2)), FragmentMembership('radical', (3, 4)))
    bonds = ((1, 2), (3, 4))
    topology = PrimaryTopology(4, numbers, bonds, (), groups,
        primary_topology_hash(numbers, bonds, (), groups), 0,
        ((1, 2, 3, 4), (2, 1, 3, 4)))
    p = PrimitiveCandidate('HH', 'R', (1, 2), 0, (), (),
        'STRETCH', 'ANGSTROM', 'PRIMARY_TOPOLOGY', 'PRIMARY_TOPOLOGY', 'frozen test')
    c = SimpleNamespace(primary_topology=topology, primitive_candidates=(p,), reference_geometry_sha256='frozen')
    result = hydrogen_abstraction_contacts(c, abstractor_fragment_id='radical',
        abstractor_atomic_numbers=[8], donor_channels={1: 'HH'})
    assert len(result.contacts) == 2
    assert len({r.symmetry_orbit_id for r in result.contacts}) == 1


def test_unequal_contact_radii_cover_every_configuration_and_union_boundary_once():
    facets = (PivotFacet((-1., 0., 0.), (0., 0., 0.), 2.),
              PivotFacet((1., 0., 0.), (0., 0., 0.), 3.),
              PivotFacet((0., 2., 0.), (0., 0., 0.), 1.))
    partition = ContactDomainPartition(('left', 'right', 'upper'), ('A', 'B', 'B'))
    centers = np.array([[-9, 1, 0], [-1, 0, 0], [0, 2, 0], [7, -8, 2], [0, 0, 0]])
    rotations = np.broadcast_to(np.eye(3), (len(centers), 3, 3))
    owners = partition.owners(facets, centers, rotations)
    independent = np.array([[np.linalg.norm(c-f.pivot_a_angstrom)/f.radius_angstrom
        for f in facets] for c in centers])
    np.testing.assert_array_equal(owners, independent.argmin(axis=1))
    assert np.all(np.eye(3)[owners].sum(axis=1) == 1)
    # The same cells own points outside and inside the union, not just facets.
    for i, facet in enumerate(facets):
        points = np.array(facet.pivot_a_angstrom)[None] + facet.radius_angstrom*np.eye(3)
        rot = np.broadcast_to(np.eye(3), (3, 3, 3))
        expected = np.ones(3, dtype=bool)
        for j, other in enumerate(facets):
            if i != j:
                expected &= np.linalg.norm(points-other.pivot_a_angstrom, axis=1) >= other.radius_angstrom
        np.testing.assert_array_equal(partition.owners(facets, points, rot) == i, expected)


def test_ties_follow_stable_ids_under_reordering_and_rigid_rotation():
    facets = (PivotFacet((-1., 0., 0.), (0., 0., 0.), 2.),
              PivotFacet((1., 0., 0.), (0., 0., 0.), 2.))
    centers = np.array([[0., .7, 0.], [.4, .7, 0.]])
    rotation = np.broadcast_to(np.eye(3), (2, 3, 3))
    p = ContactDomainPartition(('B', 'A'), ('left', 'right'))
    np.testing.assert_array_equal(p.channel_owners(facets, centers, rotation), ['right', 'right'])
    rev = ContactDomainPartition(p.contact_ids[::-1], p.channel_ids[::-1])
    np.testing.assert_array_equal(rev.channel_owners(facets[::-1], centers, rotation), ['right', 'right'])
    q = np.array([[0., -1, 0], [1., 0, 0], [0., 0, 1]])
    rotated = tuple(PivotFacet(tuple(q@f.pivot_a_angstrom), tuple(q@f.pivot_b_angstrom), f.radius_angstrom) for f in facets)
    np.testing.assert_array_equal(p.channel_owners(rotated, centers@q.T, rotation), ['right', 'right'])
    np.testing.assert_array_equal(p.minimum_scores([[1., 1.], [3., 2.]]), [1, 1])


def test_channel_aggregation_preserves_replica_correlation_and_complete_flux():
    p = ContactDomainPartition(('c1', 'c2', 'c3', 'o1'), ('CH', 'CH', 'CH', 'OH'))
    values = np.arange(2*4*3, dtype=float).reshape(2, 4, 3)
    grouped = p.aggregate(values, axis=1)
    np.testing.assert_array_equal(grouped['CH'], values[:, :3].sum(axis=1))
    np.testing.assert_array_equal(grouped['CH']+grouped['OH'], values.sum(axis=1))
    with pytest.raises(ValueError, match='nonnegative'):
        p.aggregate(-values, axis=1)


def test_real_canonical_quadrature_keeps_contact_replica_sums(tmp_path):
    fragment = RigidFragment([[-1., 0., 0.], [1., 0., 0.]], [1., 1.])
    atom = RigidFragment([[0., 0., 0.]], [1.])
    partition = ContactDomainPartition(('a', 'b'), ('left', 'right'))
    facets = (PivotFacet((-1., 0., 0.), (0., 0., 0.), 3.),
              PivotFacet((1., 0., 0.), (0., 0., 0.), 3.))
    e = CanonicalVRC(fragment, atom, lambda x: np.zeros(len(x)), potential_id='zero',
        rotationally_invariant=True, cache_directory=tmp_path, domain_partition=partition)
    result = e.estimate(facets, [200., 500.], min_power=7, max_power=7, replicates=4, relative_tolerance=.1)
    reps = np.array(result.contact_replicate_rates_cm3_molecule_s)
    np.testing.assert_allclose(reps.sum(axis=1).mean(axis=0), result.rates_cm3_molecule_s, rtol=1e-14)
    another = CanonicalVRC(fragment, atom, lambda x: np.zeros(len(x)), potential_id='zero',
        rotationally_invariant=True, domain_partition=ContactDomainPartition(('a', 'b'), ('merged', 'merged')))
    assert e._key(facets, 0, 0) != another._key(facets, 0, 0)


def test_binding_and_search_use_generic_owner_contacts_not_chemical_special_cases():
    from tests.test_vrc_tst import _automatic_atom_contract
    from matrix_kinetics import compile_oracle_smith_surfaces
    oracle, smith = _automatic_atom_contract()
    c = oracle.auxiliary_contacts[0]
    reaction = OracleReactionContacts(oracle.primary_topology.topology_hash,
        oracle.reference_geometry_sha256, (ReactionContact('reaction', c.endpoint_a, c.endpoint_b,
        'association', c.symmetry_orbit_id, c.primitive_candidate_ids, 'ORACLE', 'frozen generic contact'),))
    b = compile_oracle_smith_surfaces(oracle, smith, [1., 16.], [3., 4., 5.], reaction_contacts=reaction)
    report = b.search(lambda x: np.zeros(len(x)), [300.], potential_id='zero', rotationally_invariant=True,
        min_power=4, max_power=4, replicates=2)
    np.testing.assert_allclose(report['channel_statistics']['association']['rates_cm3_molecule_s'],
        report['rates_cm3_molecule_s'], rtol=1e-14)
    xyz = np.array([[[0., 0., 0.], [4., 0., 0.]]])
    np.testing.assert_array_equal(b.domain_owners_cartesian(xyz, surface_index=0, channels=True), ['association'])
    np.testing.assert_array_equal(b.domain_owners_cartesian(xyz, surface_index=2, channels=True), ['association'])
    np.testing.assert_allclose(b.domain_scores_cartesian(xyz), [[4.]])
    scaled = replace(reaction, contacts=(replace(reaction.contacts[0], distance_scale=2.),))
    b2 = compile_oracle_smith_surfaces(oracle, smith, [1., 16.], [3., 4., 5.], reaction_contacts=scaled)
    assert b2.surfaces[0][0].radius_angstrom == 6.
    np.testing.assert_allclose(b2.domain_scores_cartesian(xyz), [[2.]])
    assert b2.coordinate_id != b.coordinate_id
    with pytest.raises(ValueError, match='topology and geometry'):
        compile_oracle_smith_surfaces(oracle, smith, [1., 16.], [3., 4.],
            reaction_contacts=replace(reaction, topology_hash='stale'))


def test_resolved_counts_share_canonical_domain_ownership(tmp_path):
    from matrix_kinetics.vrc_resolved import variational_resolved_flux
    fragment = RigidFragment([[-1., 0., 0.], [1., 0., 0.]], [1., 1.])
    atom = RigidFragment([[0., 0., 0.]], [1.])
    partition = ContactDomainPartition(('second', 'first'), ('A', 'B'))
    engine = CanonicalVRC(fragment, atom, lambda x: np.zeros(len(x)), potential_id='zero-EJ',
        rotationally_invariant=True, domain_partition=partition)
    surfaces = [tuple(PivotFacet((a, 0., 0.), (0., 0., 0.), r) for a in [-1., 1.])
        for r in [3., 4.]]
    result = variational_resolved_flux(engine, surfaces, np.arange(0., 501., 100.),
        np.arange(3), seed=7, power=4, replicates=2, shell_order=2,
        reference='same zero', checkpoint_directory=tmp_path,
        retain_contact_contributions=True, include_separated_asymptote=True)
    grouped = partition.aggregate(result.replicate_contact_crp, axis=1)
    np.testing.assert_allclose(sum(grouped.values()), result.replicate_crp, rtol=1e-12, atol=1e-20)


def test_public_request_groups_generic_oracle_contacts_and_requires_complete_assignment():
    from tests.test_vrc_tst import _automatic_atom_contract
    from matrix_oracle import reaction_contacts_from_request
    from matrix_kinetics import compile_oracle_smith_surfaces
    oracle, smith = _automatic_atom_contract()
    records = reaction_contacts_from_request(oracle, dict(kind='oracle-contacts',
        channel_by_contact={'C1': 'addition'}, distance_scales={'C1': 1.5}))
    binding = compile_oracle_smith_surfaces(oracle, smith, [1., 16.], [3., 4.], reaction_contacts=records)
    assert binding.domain_partition.channels == ('addition',)
    assert binding.surfaces[0][0].radius_angstrom == 4.5
    with pytest.raises(ValueError, match='cover all'):
        reaction_contacts_from_request(oracle, dict(kind='oracle-contacts', channel_by_contact={}))


def test_cartesian_structural_sites_require_owner_positions_and_never_guess_centroids():
    from copy import deepcopy
    from tests.test_vrc_tst import _automatic_atom_contract
    from matrix_kinetics import compile_oracle_smith_surfaces
    oracle, smith = _automatic_atom_contract()
    binding = compile_oracle_smith_surfaces(oracle, smith, [1., 16.], [3., 4.])
    provenance = deepcopy(binding.provenance)
    provenance['attachment_records'][0]['endpoints'][0] = dict(kind='STRUCTURAL_SITE', identifier='site')
    binding = replace(binding, provenance=provenance)
    xyz = np.array([[[0., 0., 0.], [4., 0., 0.]]])
    with pytest.raises(ValueError, match='site positions'):
        binding.domain_owners_cartesian(xyz, surface_index=0)
    np.testing.assert_allclose(binding.domain_scores_cartesian(xyz,
        structural_site_positions={'site': np.array([[1., 0., 0.]])}), [[3.]])


def test_heterogeneous_separated_limit_uses_homothetic_not_additive_radii():
    partition = ContactDomainPartition(('a', 'b', 'c'), ('small', 'large', 'large'))
    facets = tuple(PivotFacet((float(i), 0., 0.), (0., 0., 0.), r)
        for i, r in enumerate([2., 4., 4.]))
    scores = np.array([[-100., 1., 3.], [-100., 2., 1.]])
    np.testing.assert_array_equal(partition.separated_owners(scores, facets), [1, 2])
