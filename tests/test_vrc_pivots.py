from types import SimpleNamespace

import numpy as np
import pytest

from matrix_kinetics.vrc_domains import ContactDomainPartition
from matrix_kinetics.vrc_pivots import PlanarPivotSite, displaced_surface, pivot_sites, refine_pivots
from matrix_kinetics.vrc_tst import PivotFacet


def freeze_spin_and_lone_pair_seed_bank(monkeypatch):
    """Isolate the saved-spin control; geometric pi seeds have separate tests."""
    import matrix_oracle.capture_electronic_sites as owner
    perceive = owner.capture_electronic_sites_from_xyzin
    def frozen_bank(*args, **kwargs):
        return tuple(site for site in perceive(*args, **kwargs) if site.kind != 'pi-site')
    monkeypatch.setattr(owner, 'capture_electronic_sites_from_xyzin', frozen_bank)


def test_planar_site_refinement_keeps_donor_contacts_and_channel_labels():
    initial = (PivotFacet((0., 0., 0.), (0., 0., 1.), 5.),
               PivotFacet((0., 0., 0.), (0., 1., 0.), 6.),
               PivotFacet((2., 0., 0.), (0., 0., 1.), 5.))
    partition = ContactDomainPartition(('a', 'b', 'c'), ('left', 'left', 'right'))
    site = PlanarPivotSite(0, (0, 1), tuple(map(tuple, np.eye(3))))
    facets, owners = displaced_surface(initial, partition, (site,), 1.1, ((.2, .3, -.4),))
    assert len(facets) == 5
    assert owners.channel_ids == ('left', 'left', 'left', 'left', 'right')
    assert [facet.pivot_a_angstrom for facet in facets[:2]] == [(.2, .3, .4), (.2, .3, -.4)]
    assert facets[-1].pivot_b_angstrom == initial[-1].pivot_b_angstrom
    assert [f.radius_angstrom for f in facets] == pytest.approx([5.5, 5.5, 6.6, 6.6, 5.5])
    with pytest.raises(ValueError, match='merged'):
        displaced_surface(initial, partition, (site,), 1., ((2., 0., 0.),))


def test_site_plane_is_derived_from_frozen_members():
    xyz = np.array(((1., 0., 3.), (0., 1., 3.), (-1., 0., 3.), (0., -1., 3.)))
    site = SimpleNamespace(site_id='ring', members=(1, 2, 3, 4), center_angstrom=np.zeros(3))
    endpoint = dict(kind='STRUCTURAL_SITE', identifier='ring')
    records = [dict(endpoints=[endpoint], facet_index=i, symmetry_orbit_id='same') for i in range(2)]
    fragment = SimpleNamespace(coordinates_angstrom=xyz-xyz.mean(0), masses_amu=np.ones(4))
    refinable, = pivot_sites(records, {'ring': site}, xyz, (fragment,), dict.fromkeys(range(1, 5), 0))
    assert refinable.facets == (0, 1)
    assert abs(refinable.frame[2][2]) == pytest.approx(1.)


def test_refinement_leaves_initial_search_range_and_replays_with_independent_seed():
    class QuadraticFlux:
        a = b = SimpleNamespace(validate_pivot=lambda position: None)
        _memory = {}
        streams = []

        def estimate(self, facets, temperatures, *, seed, replicates, **settings):
            self.streams.append(seed)
            first = facets[0]
            value = 1 + (first.radius_angstrom-6)**2 + (first.pivot_a_angstrom[0]-1.4)**2
            weights = np.broadcast_to(value / len(facets), (replicates, len(facets), 1))
            return SimpleNamespace(rates_cm3_molecule_s=(value,), contact_replicate_rates_cm3_molecule_s=weights)

    initial = (PivotFacet((0., 0., 0.), (0., 0., 0.), 4.),)
    site = PlanarPivotSite(0, (0,), tuple(map(tuple, np.eye(3))))
    engine = QuadraticFlux()
    row, = refine_pivots(engine, (initial,), (100.,), {'selected_indices':[0]},
        ContactDomainPartition(('site',), ('channel',)), (site,), seed=5,
        production_settings=dict(min_power=3, max_power=3, replicates=3))
    assert row['accepted'] and row['search_converged']
    selected = row['selected'][2][0]
    assert selected.radius_angstrom == pytest.approx(6., abs=.03)
    assert selected.pivot_a_angstrom[0] == pytest.approx(1.4, abs=.03)
    assert set(engine.streams) == {5, 7}

def test_atomic_pivot_follows_symmetry_axis_and_atom_fragment_stays_fixed():
    angle = 2*np.pi/3
    x, y = np.cos(angle), np.sin(angle)
    rotation = ((x, y, 0.), (-y, x, 0.), (0., 0., 1.))
    xyz = np.array(((0., 0., .5), (1., 0., 0.), (x, y, 0.), (x, -y, 0.), (0., 0., 6.)))
    op = SimpleNamespace(rotation=rotation, permutation=(1, 3, 4, 2, 5))
    a = SimpleNamespace(coordinates_angstrom=xyz[:4]-xyz[:4].mean(0), masses_amu=np.array([14.,1.,1.,1.]))
    b = SimpleNamespace(coordinates_angstrom=np.zeros((1,3)), masses_amu=np.array([79.]))
    record = dict(facet_index=0, endpoints=[dict(kind='ATOM', identifier='1'),dict(kind='ATOM', identifier='5')])
    site, = pivot_sites([record], {}, xyz, (a,b), {1:0,2:0,3:0,4:0,5:1}, (op,))
    assert len(site.active)==1 and not site.paired_normal
    assert abs(site.frame[site.active[0]][2]) == pytest.approx(1.)


def test_resolved_refined_facets_recombine_into_parent_contacts():
    from matrix_kinetics.vrc_resolved import variational_resolved_flux
    from matrix_kinetics.vrc_tst import CanonicalVRC, RigidFragment

    a = RigidFragment(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([12., 1., 16.]))
    b = RigidFragment(np.zeros((1, 3)), np.array([16.]))
    engine = CanonicalVRC(a, b, lambda xyz: np.zeros(len(xyz)),
                          potential_id='refined-facets', rotationally_invariant=True)
    initial = tuple(PivotFacet((x, 0., 0.), (0., 0., 0.), 5.) for x in (-.25, .25))
    refined = tuple(PivotFacet(pivot, (0., 0., 0.), 3.)
                    for pivot in [(-.25, 0., .1), (-.25, 0., -.1), (.25, 0., 0.)])
    partition = ContactDomainPartition(('a:0', 'a:1', 'b:0'), ('a', 'a', 'b'))
    result = variational_resolved_flux(
        engine, (initial, refined), [100., 300., 600.], [0., 1.],
        power=6, replicates=2, reference='free', retain_contact_contributions=True,
        surface_metadata=(None, (partition, (0, 0, 1))), baseline_surface_count=1)
    assert result.provenance['selected_surface_indices'] == [[1, 1, 1], [1, 1, 1]]
    assert result.replicate_contact_crp.shape == (2, 2, 2, 3)
    assert np.all(result.replicate_contact_crp > 0.)
    np.testing.assert_allclose(result.replicate_contact_crp.sum(axis=1), result.replicate_crp)


def test_oracle_lone_pair_and_spin_sites_seed_the_symmetry_preserving_search():
    from matrix_chem import FragmentMembership
    from matrix_kinetics.vrc_tst import RigidFragment
    from matrix_oracle.capture_electronic_sites import perceive_capture_electronic_sites

    xyz = np.array([[0., 0., 0.], [.8, .6, 0.], [-.8, .6, 0.], [5., 0., 0.]])
    topology = SimpleNamespace(natoms=4, atomic_numbers=(8, 1, 1, 35), bonds=((1, 2), (1, 3)),
        fragments=(FragmentMembership('water', (1, 2, 3)), FragmentMembership('Br', (4,))))
    electronic = perceive_capture_electronic_sites(topology, xyz, spin=[0., 0., 0., 1.])
    assert {(site.atom, site.kind) for site in electronic} == {(1, 'lone-pair'), (4, 'unpaired-electron')}
    assert electronic[1].directions == ()
    fragments = (RigidFragment(xyz[:3], [16., 1., 1.]), RigidFragment(xyz[3:], [79.]))
    reflect = SimpleNamespace(rotation=np.diag([1., 1., -1.]), permutation=(1, 2, 3, 4), max_deviation=0.)
    records = [dict(endpoints=[dict(kind='ATOM', identifier='1'), dict(kind='ATOM', identifier='4')],
                    facet_index=0)]
    site, = pivot_sites(records, {}, xyz, fragments, {1: 0, 2: 0, 3: 0, 4: 1},
                        (reflect,), electronic_sites=electronic)
    assert site.paired_normal
    kind, coordinates = site.electronic_seeds[0]
    assert kind == 'lone-pair' and len(site.electronic_seeds) == 1
    assert coordinates[-1] > 0.

    class Flux:
        a = b = SimpleNamespace(validate_pivot=lambda position: None)

        def estimate(self, facets, temperatures, *, replicates, **settings):
            x, y, z = facets[0].pivot_a_angstrom
            value = 1 + x*x + (y+.2)**2 + (abs(z)-.4)**2 + (facets[0].radius_angstrom-4.)**2
            weights = np.broadcast_to(value/len(facets), (replicates, len(facets), 1))
            return SimpleNamespace(rates_cm3_molecule_s=(value,), contact_replicate_rates_cm3_molecule_s=weights)

    initial = (PivotFacet((0., 0., 0.), (0., 0., 0.), 4.),)
    row, = refine_pivots(Flux(), (initial,), [298.], {'selected_indices': [0]},
        ContactDomainPartition(('water-Br',), ('capture',)), (site,),
        production_settings=dict(min_power=3, max_power=3, replicates=3))
    assert row['electronic_seed_families'] == ('lone-pair',)
    assert row['accepted']
    optimized = row['selected'][2]
    assert [p.pivot_a_angstrom[2] for p in optimized] == pytest.approx([.4, -.4], abs=.02)
    assert row['selected_partition'].channel_ids == ('capture', 'capture')


def test_oracle_open_shell_fragment_locates_methyl_center_from_saved_evidence(tmp_path):
    from matrix_chem import FragmentMembership
    from matrix_oracle.capture_electronic_sites import (
        capture_electronic_sites_from_xyzin, perceive_capture_electronic_sites)
    from matrix_qm.population import QMPopulationObservables, read_qm_population_section, write_qm_population_section

    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [-.5, .866, 0.], [-.5, -.866, 0.]])
    topology = SimpleNamespace(natoms=4, atomic_numbers=(6, 1, 1, 1),
        bonds=((1, 2), (1, 3), (1, 4)), fragments=(FragmentMembership('methyl', (1, 2, 3, 4)),))
    population = QMPopulationObservables(np.zeros(4), np.zeros(4), np.zeros((4, 4)), 9., 0.,
                                         spin_populations=np.array([.94, .02, .02, .02]))
    source = tmp_path/'radical.xyzin'
    source.write_text('4\nmethyl\nC 0 0 0\nH 1 0 0\nH -.5 .866 0\nH -.5 -.866 0\n')
    write_qm_population_section(source, population, source='test')
    loaded, _ = read_qm_population_section(source)
    np.testing.assert_array_equal(loaded.spin_populations, population.spin_populations)
    sites = capture_electronic_sites_from_xyzin(source, topology, xyz)
    assert {s.kind for s in sites} == {"pi-site", "unpaired-electron"}
    spin, = [s for s in sites if s.kind == "unpaired-electron"]
    fallback, = [s for s in perceive_capture_electronic_sites(topology, xyz, open_fragments=('methyl',))
                 if s.kind == 'unpaired-electron']
    assert spin.atom == fallback.atom == 1 and spin.kind == 'unpaired-electron'
    np.testing.assert_allclose(np.abs(spin.directions), [[0., 0., 1.], [0., 0., 1.]])


def test_methyl_water_spin_seeds_generate_two_off_plane_pivots(tmp_path, monkeypatch):
    freeze_spin_and_lone_pair_seed_bank(monkeypatch)
    from dataclasses import replace
    from pathlib import Path
    from shutil import copyfile

    from matrix_chem import read_molecular_symmetry
    from matrix_core import read_sectioned_lines, replace_section, section_content
    from matrix_kinetics import vrc_pivots
    from matrix_kinetics.vrc_coordinates import compile_oracle_smith_surfaces
    from matrix_oracle.reaction_contacts import hydrogen_abstraction_contacts
    from matrix_oracle.sonic_contract_builder import write_oracle_sonic_contract_from_xyzin
    from matrix_qm.xtb_population import read_xtb_population_section, write_xtb_population_section
    from matrix_smith import write_gic_definition_from_oracle_contract

    # Frozen geometry from the OH + CH4 product checkpoint and saved xTB
    # populations. The test needs no electronic calculation or flux sampling.
    fixture = Path(__file__).with_name('fixtures') / 'vrc' / 'methyl_water_spgfn2.xyzin'
    spin_path = tmp_path / 'methyl_water.xyzin'
    copyfile(fixture, spin_path)
    contract = write_oracle_sonic_contract_from_xyzin(spin_path)
    definition = write_gic_definition_from_oracle_contract(spin_path)
    symmetry = read_molecular_symmetry(spin_path).operations
    population, _ = read_xtb_population_section(spin_path)

    topology = contract.primary_topology
    assert {tuple(fragment.atoms) for fragment in topology.fragments} == {(2, 3, 4, 5), (1, 6, 7)}
    methyl_index = next(i for i, fragment in enumerate(topology.fragments) if 2 in fragment.atoms)
    pivot_attribute = ('pivot_a_angstrom', 'pivot_b_angstrom')[methyl_index]
    contacts = hydrogen_abstraction_contacts(
        contract, abstractor_fragment_id=topology.fragments[methyl_index].fragment_id,
        abstractor_atomic_numbers=(6,), donor_channels={8: 'OH-donor-test'},
    )
    assert len(contacts.contacts) == 2

    zero_path = tmp_path / 'methyl_water_zero_spin.xyzin'
    copyfile(spin_path, zero_path)
    # The population format requires the multiplicity to agree with the spin sum.
    basic = section_content(read_sectioned_lines(zero_path), 'BASIC')
    replace_section(zero_path, 'BASIC', [
        'MULTIPLICITY = 1' if line.startswith('MULTIPLICITY') else line for line in basic
    ])
    write_xtb_population_section(
        zero_path, replace(population, spin_populations=np.zeros_like(population.spin_populations),
                           multiplicity=1),
        source='zero-spin control with frozen charges and bond orders',
    )
    masses = [1.00782503223, 12., 1.00782503223, 1.00782503223, 1.00782503223, 15.99491461957, 1.00782503223]

    def record_pivot_trials(path):
        binding = compile_oracle_smith_surfaces(
            contract, definition, masses, [3.5], symmetry_operations=symmetry,
            coordinate_source=path, reaction_contacts=contacts,
        )
        anchor, = binding.surfaces
        partition = binding.domain_partition
        anchors = {contact: np.asarray(getattr(facet, pivot_attribute))
                   for contact, facet in zip(partition.contact_ids, anchor, strict=True)}
        displacements = {contact: [] for contact in anchors}

        class GeometryProbe:
            a, b = binding.fragments

            def estimate(self, facets, temperatures, *, replicates, **settings):
                for contact, facet in zip(self.domain_partition.contact_ids, facets, strict=True):
                    parent = contact.rsplit(':', 1)[0]
                    displacements[parent].append(np.asarray(getattr(facet, pivot_attribute)) - anchors[parent])
                return SimpleNamespace(
                    rates_cm3_molecule_s=(1.,),
                    contact_replicate_rates_cm3_molecule_s=np.ones((replicates, len(facets), 1)),
                )

        def evaluate_start(objective, guess, **options):
            return SimpleNamespace(nfev=1, success=objective(np.asarray(guess)) < 1e6)

        monkeypatch.setattr(vrc_pivots, 'minimize', evaluate_start)
        result, = refine_pivots(
            GeometryProbe(), binding.surfaces, [300.], {'selected_indices': [0]},
            partition, binding.refinable_sites, max_evaluations=1,
            production_settings=dict(min_power=1, max_power=1, replicates=2),
        )
        return anchor, displacements, result['electronic_seed_families']

    spin_anchor, spin_trials, spin_families = record_pivot_trials(spin_path)
    zero_anchor, zero_trials, zero_families = record_pivot_trials(zero_path)
    assert spin_anchor == zero_anchor
    assert spin_trials.keys() == zero_trials.keys() and len(spin_trials) == 2
    assert spin_families == ('unpaired-electron',)
    assert 'unpaired-electron' not in zero_families

    xyz = np.asarray(definition.reference_coordinates_angstrom)
    normal = np.cross(xyz[2] - xyz[1], xyz[3] - xyz[1])
    offset = .25 * normal / np.linalg.norm(normal)
    for contact in spin_trials:
        assert zero_trials[contact]
        for expected in (offset, -offset):
            assert any(np.allclose(trial, expected, rtol=0, atol=1e-8) for trial in spin_trials[contact])
            assert not any(np.allclose(trial, expected, rtol=0, atol=1e-8) for trial in zero_trials[contact])
