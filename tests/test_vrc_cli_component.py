from dataclasses import replace
import json
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import Boltzmann
from matrix_kinetics.vrc_tst import HARTREE_J
from matrix_kinetics.vrc_cli import main
from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower


def test_public_command_loads_portable_charge_free_potential(tmp_path):
    coefficient=-Boltzmann*300/HARTREE_J*(4/3)**6/3
    model=InterfragmentInversePower(((0,1),),(0,),[[coefficient,1e-12]],powers=(6,12),provenance='isotropic analytic control')
    (tmp_path/'potential.json').write_text(json.dumps(model.to_dict()))
    request=dict(schema='matrix.vrc.request.v1',potential_kind='interfragment-inverse-power',
        coordinate_mode='explicit-pivots-reference',zaff_artifact='potential.json',separated_energy_hartree=0.,
        energy_zero_provenance='analytic inverse powers vanish at infinity',cache_directory='cache',
        rotationally_invariant=True,temperatures_kelvin=[300.],long_range_description='inverse-sixth-power',
        fragments=[dict(coordinates_angstrom=[[0,0,0]],masses_amu=[12.]),
                   dict(coordinates_angstrom=[[0,0,0]],masses_amu=[16.])],
        surfaces=[[dict(pivot_a_angstrom=[0,0,0],pivot_b_angstrom=[0,0,0],radius_angstrom=r)]for r in [3.,4.,5.]],
        quadrature=dict(min_power=4,max_power=4,replicates=2))
    (tmp_path/'request.json').write_text(json.dumps(request))
    assert main([str(tmp_path/'request.json'),str(tmp_path/'result.json')])==0
    result=json.loads((tmp_path/'result.json').read_text())
    assert result['selected_indices']==[1]


def test_public_command_runs_planar_dynamics_and_normalization(tmp_path):
    model=InterfragmentInversePower(((0,2),),(0,),[[0.,1e-12]],powers=(6,12),provenance='nearly free')
    (tmp_path/'potential.json').write_text(json.dumps(model.to_dict()))
    plane=dict(kind='plane',pivot_a_angstrom=[0,0,0],pivot_b_angstrom=[0,0,0],
               normal_body=[0,0,1],offset_angstrom=4.,window_radius_angstrom=1.)
    request=dict(schema='matrix.vrc.request.v1',potential_kind='interfragment-inverse-power',
        coordinate_mode='explicit-pivots-reference',zaff_artifact='potential.json',separated_energy_hartree=0.,
        energy_zero_provenance='inverse powers vanish at infinity',cache_directory='cache',
        rotationally_invariant=True,temperatures_kelvin=[300.],long_range_description='control',
        fragments=[dict(coordinates_angstrom=[[0,0,-.5],[0,0,.5]],masses_amu=[12.,12.]),
                   dict(coordinates_angstrom=[[0,0,0]],masses_amu=[16.])],
        surfaces=[[plane]], capture_normalization=dict(fragment_symmetry_numbers=[2,1]),
        dynamic_recrossing=dict(steps=4,pairs=6,power=4),
        quadrature=dict(min_power=5,max_power=5,replicates=3,relative_tolerance=.05))
    (tmp_path/'request.json').write_text(json.dumps(request))
    main([str(tmp_path/'request.json'),str(tmp_path/'result.json')])
    result=json.loads((tmp_path/'result.json').read_text())
    assert result['surface_definitions'][0][0]['kind'] == 'plane'
    assert result['capture_normalization']['fragment_symmetry_numbers'] == [2,1]
    dynamics=result['dynamic_recrossing']
    assert dynamics['runs'][0]['plateau'] == 1.
    assert dynamics['corrected_rates_cm3_molecule_s'] == result['rates_cm3_molecule_s']


@pytest.fixture
def methyl_water_cli_inputs(tmp_path, monkeypatch):
    from tests.test_vrc_pivots import freeze_spin_and_lone_pair_seed_bank
    freeze_spin_and_lone_pair_seed_bank(monkeypatch)
    from matrix_core import read_sectioned_lines, replace_section, section_content
    from matrix_oracle.sonic_contract_builder import write_oracle_sonic_contract_from_xyzin
    from matrix_qm.xtb_population import read_xtb_population_section, write_xtb_population_section
    from matrix_smith import write_gic_definition_from_oracle_contract

    fixture = Path(__file__).with_name('fixtures') / 'vrc' / 'methyl_water_spgfn2.xyzin'
    spin_path = tmp_path / 'methyl_water.xyzin'
    copyfile(fixture, spin_path)
    contract = write_oracle_sonic_contract_from_xyzin(spin_path)
    definition = write_gic_definition_from_oracle_contract(spin_path)
    population, _ = read_xtb_population_section(spin_path)
    methyl = next(fragment for fragment in contract.primary_topology.fragments
                  if tuple(fragment.atoms) == (2, 3, 4, 5))

    zero_path = tmp_path / 'methyl_water_zero_spin.xyzin'
    copyfile(spin_path, zero_path)
    # Keep the population format's multiplicity consistent with the zero spin sum.
    basic = section_content(read_sectioned_lines(zero_path), 'BASIC')
    replace_section(zero_path, 'BASIC', [
        'MULTIPLICITY = 1' if line.startswith('MULTIPLICITY') else line for line in basic
    ])
    write_xtb_population_section(
        zero_path, replace(population, spin_populations=np.zeros_like(population.spin_populations), multiplicity=1),
        source='zero-spin control with frozen charges and bond orders',
    )

    model = InterfragmentInversePower(
        ((1, 5),), (0,), [[0.]], powers=(6,), provenance='geometry-only CLI regression',
    )
    (tmp_path / 'potential.json').write_text(json.dumps(model.to_dict()))
    request = dict(
        schema='matrix.vrc.request.v1', coordinate_mode='automatic-oracle-smith',
        potential_kind='interfragment-inverse-power', zaff_artifact='potential.json',
        separated_energy_hartree=0., energy_zero_provenance='constant zero control',
        rotationally_invariant=True, cache_directory='cache', temperatures_kelvin=[300.],
        long_range_description='geometry-only CLI regression',
        masses_amu=[1.00782503223, 12., 1.00782503223, 1.00782503223, 1.00782503223, 15.99491461957, 1.00782503223],
        radii_angstrom=[3., 3.5, 4.],
        reaction_contacts=dict(kind='hydrogen-abstraction', abstractor_fragment_id=methyl.fragment_id,
                               abstractor_atomic_numbers=[6], donor_channels={'8': 'OH-donor-test'}),
    )

    xyz = np.asarray(definition.reference_coordinates_angstrom)
    normal = np.cross(xyz[2] - xyz[1], xyz[3] - xyz[1])
    offset = .25 * normal / np.linalg.norm(normal)
    return spin_path, zero_path, request, offset


def _run_methyl_water_cli(coordinates, request, monkeypatch, *, preferred_direction=None):
    from matrix_kinetics import vrc_pivots
    from matrix_kinetics.vrc_tst import CanonicalVRC, FluxEstimate

    trials = []
    at_optimizer_start = False

    def record_geometry(engine, facets, temperatures_kelvin, *, replicates, **settings):
        for contact, facet in zip(engine.domain_partition.contact_ids, facets, strict=True):
            parent = contact.rsplit(':', 1)[0] if contact.count(':') == 3 else contact
            trials.append((parent, np.asarray(facet.pivot_b_angstrom), at_optimizer_start))
        # Make the CLI select the interior radius without sampling any flux.
        score = 1 + (facets[0].radius_angstrom - 3.5) ** 2
        if preferred_direction is not None and any(
            np.dot(facet.pivot_b_angstrom, preferred_direction) > .125 for facet in facets
        ):
            score -= .25
        return FluxEstimate(
            temperatures_kelvin=tuple(temperatures_kelvin), rates_cm3_molecule_s=(score,),
            standard_errors_cm3_molecule_s=(0.,), level_changes_cm3_molecule_s=(0.,),
            converged=True, power=1, replicates=replicates, exposed_fractions=(),
            evaluated_configurations=0, potential_id=engine.potential_id, scope='synthetic score',
            contact_replicate_rates_cm3_molecule_s=np.full((replicates, len(facets), 1), score / len(facets)),
        )

    def evaluate_start(objective, guess, **options):
        nonlocal at_optimizer_start
        at_optimizer_start = True
        try:
            return SimpleNamespace(nfev=1, success=objective(np.asarray(guess)) < 1e6)
        finally:
            at_optimizer_start = False

    with monkeypatch.context() as patches:
        patches.setattr(CanonicalVRC, 'estimate', record_geometry)
        patches.setattr(vrc_pivots, 'minimize', evaluate_start)
        request_path = coordinates.with_suffix('.request.json')
        output_path = coordinates.with_suffix('.result.json')
        request_path.write_text(json.dumps(dict(request, coordinate_file=coordinates.name)))
        assert main([str(request_path), str(output_path)]) == 0
    return json.loads(output_path.read_text()), trials


def test_public_command_methyl_water_pivots_disappear_without_spin(methyl_water_cli_inputs, monkeypatch):
    spin_path, zero_path, request, offset = methyl_water_cli_inputs
    quadrature = dict(min_power=1, max_power=1, replicates=2)
    request.update(quadrature=quadrature, pivot_refinement=dict(
        max_evaluations=1, pilot_power=1, pilot_replicates=2, production_settings=quadrature,
    ))
    spin_report, spin_trials = _run_methyl_water_cli(spin_path, request, monkeypatch)
    zero_report, zero_trials = _run_methyl_water_cli(zero_path, request, monkeypatch)
    spin_run, = spin_report['pivot_refinement']['runs']
    zero_run, = zero_report['pivot_refinement']['runs']
    assert spin_run['electronic_seed_families'] == ['unpaired-electron']
    assert zero_run['electronic_seed_families'] == []
    assert spin_report['domain_partition'] == zero_report['domain_partition']
    spin_anchors = spin_run['initial'][2]
    assert spin_anchors == zero_run['initial'][2]

    # The carbon is the B endpoint of both O–H abstraction contacts.
    contacts = [record['contact_id'] for record in spin_report['domain_partition']['contacts']]
    assert set(contacts) == {'ABSTRACTION:000002:000001', 'ABSTRACTION:000002:000007'}
    for contact, facet in zip(contacts, spin_anchors, strict=True):
        anchor = np.asarray(facet['pivot_b_angstrom'])
        starts = [pivot - anchor for parent, pivot, start in spin_trials if parent == contact and start]
        controls = [pivot - anchor for parent, pivot, _ in zero_trials if parent == contact]
        assert controls
        for expected in (offset, -offset):
            assert any(np.allclose(trial, expected, atol=1e-8, rtol=0) for trial in starts), (contact, expected)
            assert not any(np.allclose(trial, expected, atol=1e-8, rtol=0) for trial in controls), (contact, expected)


@pytest.mark.parametrize('sign', [1, -1], ids=['positive-normal', 'negative-normal'])
def test_resolved_cli_methyl_water_pivots_disappear_without_spin(methyl_water_cli_inputs, monkeypatch, sign):
    from matrix_kinetics import vrc_resolved

    spin_path, zero_path, request, offset = methyl_water_cli_inputs
    request.update(flux_mode='energy-total-J', energy_cm=[100., 200.], j=list(range(11)),
                   energy_reference='free')
    handoffs = []

    def record_resolved_surfaces(engine, surfaces, energy_cm, j, *, reference,
                                 surface_metadata, baseline_surface_count,
                                 retain_contact_contributions, **options):
        assert retain_contact_contributions
        handoffs.append((surfaces, surface_metadata, baseline_surface_count))

        # Identical synthetic replicas let the CLI finish its report without
        # evaluating the resolved flux. Only the first J shell has counts.
        ncontacts = len(engine.domain_partition.contact_ids)
        contacts = np.zeros((2, ncontacts, len(j), len(energy_cm)))
        contacts[:, :, 0, :] = 1 / ncontacts
        replicas = contacts.sum(axis=1)
        crp = replicas.mean(axis=0)
        return vrc_resolved.ResolvedSurfaceFlux(
            np.asarray(energy_cm), np.asarray(j), crp, np.zeros_like(crp), reference,
            dict(selected_surface_indices=np.ones_like(crp, dtype=int), scope='synthetic geometry probe'),
            replicate_crp=replicas, replicate_contact_crp=contacts,
        )

    monkeypatch.setattr(vrc_resolved, 'variational_resolved_flux', record_resolved_surfaces)
    # The CLI forwards at most one proposal per temperature. Favor a different
    # seed in each parametrized run, with the same score in its zero-spin control.
    direction = sign * offset / np.linalg.norm(offset)
    spin_report, spin_trials = _run_methyl_water_cli(spin_path, request, monkeypatch, preferred_direction=direction)
    zero_report, zero_trials = _run_methyl_water_cli(zero_path, request, monkeypatch, preferred_direction=direction)

    assert spin_report['schema'] == zero_report['schema'] == 'matrix.vrc.resolved-result.v1'
    assert spin_report['domain_partition'] == zero_report['domain_partition']
    assert 'contact_crp' not in spin_report and 'replicate_crp' not in spin_report
    assert len(spin_report['pivot_proposals']) == 1
    assert zero_report['pivot_proposals'] == []

    (spin_surfaces, spin_metadata, spin_baseline), (zero_surfaces, zero_metadata, zero_baseline) = handoffs
    assert spin_baseline == zero_baseline == len(request['radii_angstrom'])
    assert spin_surfaces[:spin_baseline] == zero_surfaces
    assert spin_metadata[:spin_baseline] == zero_metadata == (None,) * zero_baseline
    proposal, = spin_surfaces[spin_baseline:]
    (_, parent_indices), = spin_metadata[spin_baseline:]
    base_contacts = [record['contact_id'] for record in spin_report['domain_partition']['contacts']]
    assert set(base_contacts) == {'ABSTRACTION:000002:000001', 'ABSTRACTION:000002:000007'}
    assert sorted(parent_indices) == list(range(len(base_contacts)))
    for facet, index in zip(proposal, parent_indices, strict=True):
        contact = base_contacts[index]
        origin = np.asarray(zero_surfaces[1][index].pivot_b_angstrom)
        np.testing.assert_allclose(np.asarray(facet.pivot_b_angstrom) - origin, sign * offset, atol=1e-8, rtol=0)
        starts = [pivot - origin for parent, pivot, start in spin_trials if parent == contact and start]
        controls = [pivot - origin for parent, pivot, _ in zero_trials if parent == contact]
        assert controls
        for expected in (offset, -offset):
            assert any(np.allclose(trial, expected, atol=1e-8, rtol=0) for trial in starts), (contact, expected)
            assert not any(np.allclose(trial, expected, atol=1e-8, rtol=0) for trial in controls), (contact, expected)


@pytest.fixture
def methyl_water_quadrature_model():
    return InterfragmentInversePower(
        ((1, 5),), (0,), [[-8.e-4, 2.5e-5]], powers=(6, 12),
        softening_angstrom=.7, provenance='analytic C–O interaction for a quadrature smoke test',
    )


@pytest.mark.parametrize('with_spin', [True, False], ids=['saved-spin', 'zero-spin'])
def test_resolved_cli_methyl_water_real_quadrature_closes_per_replica(
    methyl_water_cli_inputs, methyl_water_quadrature_model, monkeypatch, with_spin,
):
    from matrix_kinetics import vrc_pivots, vrc_resolved

    spin_path, zero_path, request, _ = methyl_water_cli_inputs
    coordinates = spin_path if with_spin else zero_path
    model = methyl_water_quadrature_model
    (coordinates.parent / request['zaff_artifact']).write_text(json.dumps(model.to_dict()))
    energies = [50., 150., 300.]
    shells = [0, 1, 2, 3]
    replicas = 3
    request.update(
        coordinate_file=coordinates.name, flux_mode='energy-total-J', energy_reference='free',
        energy_cm=energies, j=shells, long_range_description='softened C–O inverse powers',
        energy_zero_provenance='inverse powers vanish at separation',
        resolved_quadrature=dict(seed=37, power=6, replicates=replicas, angular_sampling='locked-inertia'),
    )

    refine = vrc_pivots.refine_pivots
    integrate = vrc_resolved.variational_resolved_flux
    resolved_runs = []

    def bounded_refine(*args, **settings):
        settings.update(pilot_power=5, max_evaluations=8,
                        production_settings=dict(min_power=6, max_power=6, replicates=3))
        return refine(*args, **settings)

    def check_contact_counts(engine, *args, **settings):
        result = integrate(engine, *args, **settings)
        contact_ids = engine.domain_partition.contact_ids
        resolved_runs.append((contact_ids, result))
        assert set(contact_ids) == {
            'ABSTRACTION:000002:000001', 'ABSTRACTION:000002:000007',
        }
        assert result.provenance['production_energy_evaluations'] > 0
        counts = result.replicate_contact_crp
        assert counts.shape == (replicas, 2, len(shells), len(energies))
        assert np.all(counts.sum(axis=(2, 3)) > 0)
        np.testing.assert_allclose(counts.sum(axis=1), result.replicate_crp, rtol=1e-12, atol=1e-12)
        return result

    monkeypatch.setattr(vrc_pivots, 'refine_pivots', bounded_refine)
    monkeypatch.setattr(vrc_resolved, 'variational_resolved_flux', check_contact_counts)
    request_path = coordinates.with_suffix('.request.json')
    output_path = coordinates.with_suffix('.result.json')
    request_path.write_text(json.dumps(request))
    # The deliberately short J grid leaves the convergence criterion unmet.
    assert main([str(request_path), str(output_path), '--export-contact-crp']) == 2
    (contact_ids, result), = resolved_runs
    report = json.loads(output_path.read_text())
    assert report['schema'] == 'matrix.vrc.resolved-result.v1'
    assert report['replicate_crp_axes'] == ['replicate', 'j', 'energy_cm']
    assert set(report['contact_crp']) == set(contact_ids)
    exported = []
    for i, contact in enumerate(contact_ids):
        entry = report['contact_crp'][contact]
        assert entry['channel_id'] == 'OH-donor-test'
        np.testing.assert_array_equal(entry['replicate_crp'], result.replicate_contact_crp[:, i])
        exported.append(entry['replicate_crp'])
    np.testing.assert_array_equal(report['replicate_crp'], result.replicate_crp)
    np.testing.assert_allclose(np.sum(exported, axis=0), report['replicate_crp'], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(report['crp'], result.replicate_crp.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(
        report['channel_statistics']['OH-donor-test']['replicate_rates_cm3_molecule_s'],
        report['replicate_rates_cm3_molecule_s'], rtol=1e-12,
    )
    assert any(
        site['kind'] == 'unpaired-electron' and site['atom'] == 2
        for site in report['coordinate_construction']['electronic_pivot_seeds']
    ) == with_spin


def test_resolved_methyl_water_displaced_spin_pivots_close_per_replica(
    methyl_water_cli_inputs, methyl_water_quadrature_model,
):
    from matrix_chem import read_molecular_symmetry, read_oracle_sonic_contract
    from matrix_kinetics.vrc_coordinates import compile_oracle_smith_surfaces
    from matrix_kinetics.vrc_pivots import displaced_surface
    from matrix_kinetics.vrc_resolved import variational_resolved_flux
    from matrix_oracle import reaction_contacts_from_request
    from matrix_smith import read_gic_definition_from_xyzin

    spin_path, _, request, normal_offset = methyl_water_cli_inputs
    contract = read_oracle_sonic_contract(spin_path)
    binding = compile_oracle_smith_surfaces(
        contract, read_gic_definition_from_xyzin(spin_path), request['masses_amu'], [3.5],
        coordinate_source=spin_path, symmetry_operations=read_molecular_symmetry(spin_path).operations,
        reaction_contacts=reaction_contacts_from_request(contract, request['reaction_contacts']),
    )
    model = methyl_water_quadrature_model
    engine = binding.engine(model, potential_id=model.potential_id, rotationally_invariant=True)
    partition = binding.domain_partition
    assert set(partition.contact_ids) == {'ABSTRACTION:000002:000001', 'ABSTRACTION:000002:000007'}

    initial, = binding.surfaces
    site, = [site for site in binding.refinable_sites if site.electronic_seeds]
    assert [kind for kind, _ in site.electronic_seeds] == ['unpaired-electron', 'unpaired-electron']
    energies = [50., 150., 300.]
    shells = [0, 1, 2, 3]
    replicas = 3
    directions = set()
    for _, seed in site.electronic_seeds:
        coordinates = np.zeros(3)
        coordinates[list(site.active)] = seed
        facets, displaced_partition = displaced_surface(initial, partition, (site,), 1., (coordinates,))
        parents = tuple(partition.contact_ids.index(child.rsplit(':', 1)[0])
                        for child in displaced_partition.contact_ids)
        assert sorted(parents) == [0, 1]
        shifts = np.array([np.asarray(facet.pivot_b_angstrom) - initial[parent].pivot_b_angstrom
                           for facet, parent in zip(facets, parents, strict=True)])
        direction = int(np.sign(shifts[0] @ normal_offset))
        assert direction in (-1, 1)
        np.testing.assert_allclose(
            shifts, np.broadcast_to(direction * normal_offset, shifts.shape), rtol=0, atol=1e-8,
        )
        directions.add(direction)

        # Integrate each actual seed surface on its own so both are exercised
        # regardless of which surface would win the variational search.
        result = variational_resolved_flux(
            engine, (facets,), energies, shells, reference='free', seed=37,
            power=6, replicates=replicas, angular_sampling='locked-inertia',
            retain_contact_contributions=True, surface_metadata=((displaced_partition, parents),),
            baseline_surface_count=1,
        )
        assert result.provenance['production_energy_evaluations'] > 0
        counts = result.replicate_contact_crp
        assert counts.shape == (replicas, 2, len(shells), len(energies))
        assert np.all(counts.sum(axis=(2, 3)) > 0)
        np.testing.assert_allclose(counts.sum(axis=1), result.replicate_crp, rtol=1e-12, atol=1e-12)

    assert directions == {-1, 1}
