"""Frozen commitment geometry, first events, restart and uncensored statistics."""
from copy import deepcopy
import hashlib
import json

import numpy as np
import pytest

from matrix_kinetics.vrc_first_passage import (
    PROTOCOL_SCHEMA, KeckCaptureClassifier, KeckPairTracker,
    summarize_keck_pairs, run_keck_analysis,
)


def protocol():
    return dict(schema=PROTOCOL_SCHEMA, potential_id='qualified-fixture', model_sha256='a'*64,
        fragments=[[0, 1], [2, 3]], contact_observation_columns=[0, 1, 2, 3],
        inner_distance_columns=[0, 1, 2, 3], radius_angstrom=5.,
        enclosing_surface_radii_angstrom=[[4., 4., 4., 4.]], primary='primary',
        cases=[dict(name='primary', inner_radii_angstrom=[2.5]*4,
            maximum_energy_hartree=-.001, escape_angstrom=8.),
            dict(name='tight', inner_radii_angstrom=[2.1]*4,
            maximum_energy_hartree=-.002, escape_angstrom=10.)],
        references_angstrom=[[[0,0,0], [0,1,0], [2,0,0], [2,1,0]]],
        reference_energies_hartree=[-.01])


def test_first_hit_and_restart_reproduce_contiguous_history():
    classifier = KeckCaptureClassifier(protocol())
    values = np.array([[-.0005,3.,3.,3.,3.],[-.004,2.,2.,2.,2.],[0,9.,9.,9.,9.]])
    whole = KeckPairTracker(classifier)
    whole.replay(1, values, first_step=1, time_step_fs=.125)
    split = KeckPairTracker(classifier)
    split.replay(1, values[:1], first_step=1, time_step_fs=.125)
    split = KeckPairTracker.from_dict(json.loads(json.dumps(split.to_dict())), classifier)
    split.replay(1, values[1:], first_step=2, time_step_fs=.125)
    assert split.to_dict() == whole.to_dict()
    assert split.fates[1] == dict(primary='complex_core', tight='complex_core')
    assert split.times_fs[1]['primary'] == .25
    split.replay(-1, [[0, 11.,11.,11.,11.]], first_step=1, time_step_fs=.125)
    assert split.bounds() == dict(primary=(1,1), tight=(1,1))
    with pytest.raises(ValueError, match='contiguous'):
        split.replay(1, values[:1], first_step=9, time_step_fs=.125)


def test_decisive_zero_skips_only_unneeded_companion():
    tracker = KeckPairTracker(KeckCaptureClassifier(protocol()))
    tracker.replay(1, [[0,6.,6.,6.,6.]], first_step=1, time_step_fs=.125, close_pair=True)
    assert not tracker.branch_required(-1)
    assert tracker.bounds() == dict(primary=(0,0), tight=(0,0))
    assert all(f == 'not_required' for f in tracker.fates[-1].values())


@pytest.mark.parametrize('mutate', [
    lambda p: p.update(fragments=[[0.,1.], [2.,3.]]),
    lambda p: p.update(inner_distance_columns=[.5]),
    lambda p: p.update(contact_observation_columns=[True]),
    lambda p: p.update(model_sha256='not-a-hash'),
    lambda p: p['cases'][0].update(inner_radii_angstrom=[2.]*4),
    lambda p: p['cases'][0].update(maximum_energy_hartree=0.1),
    lambda p: p['cases'][0].update(persistence_fs=1.),
])
def test_invalid_or_nonabsorbing_protocol_is_rejected(mutate):
    spec = protocol(); mutate(spec)
    with pytest.raises(ValueError):
        KeckCaptureClassifier(spec)


def test_changed_classifier_requires_raw_replay():
    classifier = KeckCaptureClassifier(protocol())
    saved = KeckPairTracker(classifier).to_dict()
    modified = protocol(); modified['cases'][0]['escape_angstrom'] = 9.
    with pytest.raises(ValueError, match='replay'):
        KeckPairTracker.from_dict(saved, KeckCaptureClassifier(modified))
    saved['times_fs']['1']['primary'] = .125
    with pytest.raises(ValueError):
        KeckPairTracker.from_dict(saved, classifier)


def test_missing_paths_retain_full_denominator_and_no_half_factor():
    args = dict(case_names=['primary'], primary='primary', positive_launch_flux=2.,
        reference_vrc_rate=1., flux_convention='one_way')
    result = summarize_keck_pairs(['a','b','c','d'], {'a':{'primary':[1,1]}, 'b':{'primary':[0,0]}}, **args)
    case = result['cases']['primary']
    assert case['recrossing_factor_bounds'] == [.5, 1.5]
    assert case['unresolved'] == ['c','d']
    assert case['binomial_confidence_interval'][0] < .5
    assert case['binomial_confidence_interval'][1] > 1.5
    assert not result['qualified']
    done = summarize_keck_pairs(['a','b'], {'a':{'primary':[1,1]}, 'b':{'primary':[0,0]}}, **args)
    assert done['cases']['primary']['recrossing_factor'] == 1.
    with pytest.raises(ValueError):
        summarize_keck_pairs(['a','a'], {}, **args)
    with pytest.raises(ValueError, match='unknown'):
        summarize_keck_pairs(['a','b'], {'a':{'typo':[1,1]}}, **args)


def test_bane_analysis_checks_exact_record_bytes(tmp_path):
    from matrix_kinetics.bane import run
    records = tmp_path/'records.json'
    records.write_text(json.dumps(dict(schema='matrix.bane.keck_records.v1', potential_id='test',
        launch_ids=['a','b'],case_names=['primary'], primary='primary',
        records=[dict(launch_id='a',cases={'primary':[1,1]}),dict(launch_id='b',cases={'primary':[0,0]})])))
    request=tmp_path/'request.json'; output=tmp_path/'out.json'
    request.write_text(json.dumps(dict(schema='matrix.bane.keck_analysis_request.v1', potential_id='test',
        records_file='records.json', records_sha256=hashlib.sha256(records.read_bytes()).hexdigest(),
        positive_launch_flux=2., reference_vrc_rate=1., flux_convention='one_way')))
    assert run('B',request,output) == 0
    assert json.loads(output.read_text())['cases']['primary']['recrossing_factor'] == 1.
    records.write_text(records.read_text()+'\n')
    with pytest.raises(ValueError, match='changed'):
        run_keck_analysis(request)


def test_spherical_displaced_pivots_are_preserved_exactly():
    from matrix_kinetics.vrc_resolved import _surface_families_provenance
    from matrix_kinetics.vrc_tst import PivotFacet
    surfaces = [(PivotFacet((0.,.2,0.), (.1,0.,0.), 4.),),
                (PivotFacet((0.,.3,0.), (.1,0.,0.), 4.),)]
    record = _surface_families_provenance(surfaces)
    assert record['surface_radii_angstrom'] == [[4.], [4.]]
    assert record['surface_definitions'][0] != record['surface_definitions'][1]
    for facets, specs in zip(surfaces, record['surface_definitions']):
        rebuilt = []
        for spec in specs:
            spec = dict(spec); assert spec.pop('kind') == 'sphere'
            rebuilt.append(PivotFacet(**spec))
        assert tuple(rebuilt) == facets


@pytest.mark.parametrize('guarded', [False, True])
def test_native_mifune_pair_continues_without_repeating_steps(guarded):
    from dataclasses import replace
    from scipy.constants import physical_constants
    from matrix_mifune.cartesian import AnalyticEvaluation
    from matrix_mifune.rigid import RigidBodyState, RigidBodyVelocityVerlet, RigidBodyCollisionGuard
    from matrix_kinetics.vrc_first_passage import KeckDynamicsSession

    class Constant:
        def energy_gradient(self, xyz):
            return AnalyticEvaluation(-.01, np.zeros_like(xyz))

    classifier = KeckCaptureClassifier(protocol())
    bohr_a = physical_constants['Bohr radius'][0]*1.e10
    state = RigidBodyState.from_body_geometries(
        (np.array([[0,0,0],[0,1,0]])/bohr_a, np.array([[4,0,0],[4,1,0]])/bohr_a),
        (np.ones(2),np.ones(2)))
    plus = replace(state, linear_velocities_bohr_per_atomic_time=np.array([[0,0,0],[-.2,0,0]]),
        energy_hartree=-.01, atomic_gradient_hartree_per_bohr=np.zeros((4,3)))
    minus = replace(plus, linear_velocities_bohr_per_atomic_time=-plus.linear_velocities_bohr_per_atomic_time)
    force, integrator = Constant(), RigidBodyVelocityVerlet(2.)
    if guarded:
        integrator = RigidBodyCollisionGuard(integrator, maximum_subdivisions=16,
            maximum_energy_error_rate_hartree_per_atomic_time=1.e-10, energy_roundoff_allowance_hartree=1.e-12)
    options = dict(launch_id='launch-1', force_implementation_id='constant-test-v1')
    whole = KeckDynamicsSession.from_launch(classifier,{1:plus,-1:minus},force,integrator,**options)
    full_frames=[]
    whole.advance(force,integrator,maximum_steps=64,
        frame_sink=lambda s,n,x,o:full_frames.append((s,n,x)))
    split = KeckDynamicsSession.from_launch(classifier,{1:plus,-1:minus},force,integrator,**options)
    split_frames=[]
    sink=lambda s,n,x,o:split_frames.append((s,n,x))
    split.advance(force,integrator,maximum_steps=2,frame_sink=sink)
    saved=json.loads(json.dumps(split.to_dict()))
    split = KeckDynamicsSession.from_dict(saved,classifier,force,integrator,**options)
    split.advance(force,integrator,maximum_steps=64,frame_sink=sink)
    assert split.tracker.bounds() == whole.tracker.bounds() == dict(primary=(1,1),tight=(1,1))
    assert split.tracker.to_dict() == whole.tracker.to_dict()
    assert sorted((s,n) for s,n,_ in full_frames)==sorted((s,n) for s,n,_ in split_frames)
    assert len(set((s,n) for s,n,_ in split_frames))==len(split_frames)
    for sign in (1,-1):
        np.testing.assert_allclose(split.states[sign].atomic_coordinates_bohr(),
            whole.states[sign].atomic_coordinates_bohr(),atol=1.e-12,rtol=0)
    with pytest.raises(ValueError,match='incompatible'):
        KeckDynamicsSession.from_dict(saved,classifier,force,RigidBodyVelocityVerlet(1.),**options)
    damaged=deepcopy(saved);damaged['initial_total_energies']['1']+=.01
    with pytest.raises(ValueError,match='disagree'):
        KeckDynamicsSession.from_dict(damaged,classifier,force,integrator,**options)
    with pytest.raises(ValueError,match='reversed'):
        KeckDynamicsSession.from_launch(classifier,{1:plus,-1:plus},force,integrator,**options)



def test_paired_boundary_bound_covers_every_unfinished_assignment():
    from itertools import product
    ids = [str(i) for i in range(20)]
    records = {i:dict(primary=[1,1], control=[1,1]) for i in ids[:-2]}
    records[ids[-2]]=dict(primary=[0,1],control=[0,1])
    summary=summarize_keck_pairs(ids, records, case_names=['primary','control'],primary='primary',
        positive_launch_flux=1.5, reference_vrc_rate=1.,flux_convention='one_way')
    bound=summary['paired_boundary_controls']['control']
    for bits in product([0,1],repeat=4):
        differences=np.r_[np.zeros(18),bits[1]-bits[0],bits[3]-bits[2]]*1.5
        actual=abs(differences.mean())+2*differences.std(ddof=1)/np.sqrt(len(ids))
        assert actual <= bound['absolute_change_plus_two_SE_upper_bound']+1.e-14
    assert not summary['all_boundary_controls_pass']
