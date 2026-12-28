from copy import deepcopy
import json
import numpy as np
import pytest
from test_coupled_thermal_workflow import request
from matrix_trinity.coupled_thermal_workflow import run_coupled_thermal_workflow
from matrix_trinity.coupled_extended_workflow import run_extended_thermal_workflow


def extended():
    r=request();r['schema']='matrix.trinity.coupled_thermal_request.v2'
    r['optical']=dict(derivatives_au=np.zeros((1,2,3)).tolist(),representation='diabatic',joint_phase_qualification='PASS')
    r['dvr']=None;r['motion_partition']=dict(all_quantum_modes=['q1'],harmonic_bath_modes=['q1'],dvr_modes=[])
    r['controls'].pop('reduce_components')
    r['controls'].update(initial_dvr_levels=0,minimum_initial_probability=.999)
    return r


def test_extended_fc_reproduces_qualified_v1_route():
    old=run_coupled_thermal_workflow(request());new=run_extended_thermal_workflow(extended())
    np.testing.assert_allclose(new['density_au2_per_cm'],old['density_au2_per_cm'],atol=1e-12)
    assert new['status']=='basis_quadrature_and_thermal_checks_passed'


def test_joint_ht_and_coupling_phase_reversal_preserves_spectrum():
    r=extended();r['operator']='FCHT';r['optical']['representation']='adiabatic'
    r['optical']['derivatives_au']=[[[.04,.02,0.],[.03,-.05,0.]]]
    a=run_extended_thermal_workflow(r)
    r['couplings'][0]['phase_sign']=-1;r['transition_dipoles_au'][1]=[0.,-.5,0.]
    r['optical']['derivatives_au'][0][1]=[-.03,.05,0.]
    b=run_extended_thermal_workflow(r)
    np.testing.assert_allclose(a['density_au2_per_cm'],b['density_au2_per_cm'],atol=1e-12)


def test_complete_dvr_request_preserves_finite_initial_thermal_trace():
    r=extended();r.update(frequencies_cm=[],initial_gradient_cm=[],diagonal_gradients_cm=[],
        coordinate_map_bohr=[[],[],[]],couplings=[],nuclear_model='harmonic_LVC+DVR')
    r['optical']['derivatives_au']=[]
    r['motion_partition']=dict(all_quantum_modes=['lam'],harmonic_bath_modes=[],dvr_modes=['lam'])
    r['controls'].update(weights=[],budgets=[0,1],initial_dvr_levels=2)
    ref=r['reference'];mu=np.zeros((2,3,2,2));mu[0,0]=np.eye(2);mu[1,1]=.5*np.eye(2)
    r['dvr']=dict(coordinate_basis_id=ref['coordinate_basis_id'],geometry_id=ref['geometry_id'],
        electronic_gauge_id=ref['electronic_gauge_id'],coefficient_basis_id='qualified-DVR-basis',
        initial_hamiltonian_cm=np.diag([0.,400.]).tolist(),
        final_hamiltonian_cm=np.diag([25000.,25400.,26000.,26400.]).tolist(),
        dipole_operators_au=mu.tolist(),electronic_origins_included=True,
        initial_reference_model='shared_S0_path_frozen_SAM',source_fit_sha256='2'*64,
        qualification={k:'PASS' for k in ['fit','kinetic','basis','domain','operator_partition']})
    result=run_extended_thermal_workflow(r)
    assert result['status']=='basis_quadrature_and_thermal_checks_passed'
    grid=np.array(r['controls']['grid_cm']);expected=np.zeros(len(grid))
    for energy,strength in [(25000.,1.),(26000.,.25)]:
        expected+=strength*np.exp(-.5*((grid-energy)/50.)**2)/(50.*np.sqrt(2*np.pi))
    np.testing.assert_allclose(result['density_au2_per_cm'],expected,atol=1e-12)
    r['dvr']['qualification']['operator_partition']='pending'
    with pytest.raises(ValueError,match='qualified owned DVR'):run_extended_thermal_workflow(r)


@pytest.mark.parametrize('change,message',[
    (lambda r:r['motion_partition'].update(dvr_modes=['q1']),'exactly once'),
    (lambda r:r['optical'].update(joint_phase_qualification='pending'),'common-gauge'),
    (lambda r:r['optical'].update(representation='adiabatic'),'coupled FC'),
])
def test_incomplete_operator_or_coordinate_partitions_fail(change,message):
    r=extended();change(r)
    with pytest.raises(ValueError,match=message):run_extended_thermal_workflow(r)


def test_keymaker_dispatches_v2_and_preserves_v1_protocol(tmp_path):
    from matrix_gui.keymaker_cli import run
    from matrix_core import resolve_keymaker_protocol
    r=extended();r['operator']='FCHT';r['optical']['derivatives_au']=[[[.01,0.,0.],[0.,.02,0.]]]
    source=tmp_path/'request.json';out=tmp_path/'result.json';source.write_text(json.dumps(r))
    assert run(['--coupled-thermal-vibronic',str(source),'--coupled-thermal-output',str(out)])==0
    result=json.loads(out.read_text());p=resolve_keymaker_protocol('sati-coupled-thermal-vibronic.v2')
    assert result['keymaker_protocol_sha256']==p.sha256
    assert resolve_keymaker_protocol('sati-coupled-thermal-vibronic.v1').owner_api=='matrix_trinity.coupled_thermal_workflow'
