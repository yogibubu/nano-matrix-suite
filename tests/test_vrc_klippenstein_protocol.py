"""The literature rule is geometric, paired, frozen and restart-auditable."""
from dataclasses import FrozenInstanceError
import hashlib
import json
import os
from pathlib import Path
import shutil
import numpy as np
import pytest
from matrix_kinetics.vrc_klippenstein import load_frozen_definition,KlippensteinKeckClassifier,write_execution_lock,validate_execution_lock,digest,METHOD_SHA256,APPLICATION_SHA256
from matrix_kinetics.vrc_first_passage import KeckPairTracker

ROOT=Path(os.environ.get('BANE_KLIP_DEFINITION',Path(__file__).resolve().parents[1]/'protocols/keymaker/vrc-keck-klippenstein.v1'))


def observations(classifier,distances,energy):
    value=np.full((len(distances),1+classifier.nuclear_distance_count),20.)
    value[:,0]=energy
    value[:,1+classifier.contact_columns]=np.asarray(distances)[:,None]
    return value


def test_first_crossings_follow_the_published_binary_rule_and_reverse_order():
    c=KlippensteinKeckClassifier(load_frozen_definition(ROOT),298)
    t=KeckPairTracker(c)
    t.replay(1,observations(c,[4.,2.,6.],100.),first_step=1,time_step_fs=.125)
    t.replay(-1,observations(c,[6.,12.,2.],100.),first_step=1,time_step_fs=.125)
    assert all(v==(1,1) for v in t.bounds().values())
    bad=KeckPairTracker(c)
    bad.replay(1,observations(c,[6.,2.],-.5),first_step=1,time_step_fs=.125)
    bad.close_decided()
    assert all(v==(0,0) for v in bad.bounds().values())
    reverse=KeckPairTracker(c)
    reverse.replay(1,observations(c,[2.],0.),first_step=1,time_step_fs=.125)
    reverse.replay(-1,observations(c,[2.,12.],0.),first_step=1,time_step_fs=.125)
    assert all(v==(0,0) for v in reverse.bounds().values())


def test_fate_has_no_binding_energy_or_minimum_membership_filter():
    c=KlippensteinKeckClassifier(load_frozen_definition(ROOT),500)
    masks=[c.candidate_masks(observations(c,[2.,3.,5.,12.],e)) for e in (-100.,0.,100.)]
    for i in range(3):
        np.testing.assert_array_equal(masks[0][i],masks[1][i]);np.testing.assert_array_equal(masks[0][i],masks[2][i])
    assert c.below_asymptote_shortcut is False and c.production_ready is False
    with pytest.raises(FrozenInstanceError):c.launch_radius=99.
    with pytest.raises(ValueError):c.contact_columns[0]=0
    assert c.launch_radius==4.5


def test_scientific_changes_cannot_be_hidden_by_rehashing_the_sidecar(tmp_path):
    for name in ('protocol.json','oh-methanol-application.json','LOCK.json'):shutil.copyfile(ROOT/name,tmp_path/name)
    p=tmp_path/'oh-methanol-application.json';value=json.loads(p.read_text());value['primary_inner_distance_angstrom']=2.5;p.write_text(json.dumps(value))
    lock=tmp_path/'LOCK.json';x=json.loads(lock.read_text());x['canonical_sha256'][p.name]=digest(value);lock.write_text(json.dumps(x))
    with pytest.raises(ValueError,match='immutable'):load_frozen_definition(tmp_path)


def test_existing_lock_cannot_change_inputs_or_bypass_preflight(tmp_path):
    d=load_frozen_definition(ROOT);path=tmp_path/'execution.json'
    with pytest.raises(ValueError,match='complete'):write_execution_lock(path,d,{})
    names=['PES_qualification','canonical_launch_selection','inner_union_containment','independent_one_way_flux','matched_EJ_denominator','initial_states','numerical_owners']
    evidence={}
    fixture=tmp_path/'unit-test-input.json';fixture.write_text('{}')
    for name in names:
        f=tmp_path/(name+'.json');f.write_text(json.dumps(dict(schema='matrix.bane.klippenstein_preflight.v1',
            gate=name,passed=True,method_sha256=METHOD_SHA256,application_sha256=APPLICATION_SHA256,
            input_sha256={str(fixture):hashlib.sha256(fixture.read_bytes()).hexdigest()})))
        evidence[name]={'file':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'passed':True}
    write_execution_lock(path,d,evidence)
    assert validate_execution_lock(path,d)['protocol_id']=='vrc-keck-klippenstein.v1'
    assert KlippensteinKeckClassifier(d,298,execution_lock=path).production_ready
    (tmp_path/'initial_states.json').write_text('changed')
    with pytest.raises(ValueError,match='changed'):validate_execution_lock(path,d)


def test_reference_protocol_constants_and_system_adaptation_are_distinct():
    d=load_frozen_definition(ROOT)
    assert d.method['reference_CH3_H']==dict(inner_distance_bohr=2.8,outer_distance_bohr=15.,trajectories_per_reported_result=10000)
    assert d.application['primary_inner_distance_angstrom']==2.20
    assert d.application['primary_outer_distance_bohr']==15.



def test_dynamics_refuses_an_unsealed_definition():
    from matrix_kinetics.vrc_first_passage import KeckDynamicsSession
    c=KlippensteinKeckClassifier(load_frozen_definition(ROOT),298)
    with pytest.raises(ValueError,match='execution lock'):
        KeckDynamicsSession.from_launch(c,{1:None,-1:None},None,None,
            launch_id='test',force_implementation_id='test')
