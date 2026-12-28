"""Actual KeyMaker quadratic dispatch and mixed momentum tensor projection."""
from copy import deepcopy
import json
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from matrix_trinity.coupled_extended_workflow import run_extended_thermal_workflow,_mixed_dvr_operators
from matrix_trinity.coupled_dvr_thermal import CoupledDVRThermalOperator
from matrix_trinity.quadratic_thermofield import weighted_linear_thermal_operator
from matrix_trinity.thermofield_lvc import _counts,_occupations


def request():
    from test_coupled_thermal_workflow import request as base
    r=base();r['schema']='matrix.trinity.coupled_thermal_request.v3'
    r['operator']='FCHT';r['nuclear_model']='VH_quadratic'
    r['optical']=dict(derivatives_au=[[[.04,0.,0.],[0.,.03,0.]]],
        representation='adiabatic',joint_phase_qualification='PASS')
    r['dvr']=None
    r['motion_partition']=dict(all_quantum_modes=['q1'],harmonic_bath_modes=['q1'],dvr_modes=[])
    r['quadratic_fields']=dict(pes_model='VH',potential_cm=[[[750.]],[[680.]]],
        kinetic_cm=[[[700.]],[[700.]]],representation='adiabatic',
        coordinate_basis_id=r['reference']['coordinate_basis_id'],geometry_id=r['reference']['geometry_id'],
        joint_transport_qualification='PASS')
    del r['controls']['reduce_components']
    r['controls'].update(initial_dvr_levels=0,minimum_initial_probability=1.,budgets=[10,14])
    return r


def test_real_keymaker_v3_route_and_joint_state_phase_covariance(tmp_path):
    from matrix_gui.keymaker_cli import run
    from matrix_core import resolve_keymaker_protocol
    r=request();inp=tmp_path/'request.json';out=tmp_path/'result.json';inp.write_text(json.dumps(r))
    assert run(['--coupled-thermal-vibronic',str(inp),'--coupled-thermal-output',str(out)])==0
    a=json.loads(out.read_text());assert a['nuclear_model']=='VH_quadratic'
    assert a['schema']=='matrix.trinity.coupled_thermal_result.v3'
    assert a['keymaker_protocol_sha256']==resolve_keymaker_protocol('sati-coupled-thermal-vibronic.v3').sha256
    assert a['status']=='basis_quadrature_and_thermal_checks_passed'
    r['couplings'][0]['phase_sign']=-1
    r['transition_dipoles_au'][1]=[0.,-.5,0.]
    r['optical']['derivatives_au'][0][1]=[0.,-.03,0.]
    b=run_extended_thermal_workflow(r)
    np.testing.assert_allclose(a['density_au2_per_cm'],b['density_au2_per_cm'],atol=2e-11)


def test_mixed_momentum_and_coordinate_actions_match_explicit_product_matrix():
    weights=[1,1];budget=3;controls=dict(maximum_states=10000,maximum_bytes=10**7)
    q=csr_matrix([[0.,1.],[1.,0.]]);pimag=csr_matrix([[0.,-1.],[1.,0.]])
    packet=dict(potential_cm=[q.toarray().tolist()],momentum_imag_cm=[pimag.toarray().tolist()],
        initial_potential_cross_cm=np.zeros((1,2,2)).tolist(),
        initial_momentum_imag_cross_cm=np.zeros((1,2,2)).tolist())
    final,mixed=_mixed_dvr_operators(packet,np.eye(2),np.array([700.]),np.array([13.]),
        np.array([.04]),weights,budget,controls)
    nb=int(_counts(np.array(weights,np.int64),budget)[0,budget])
    bath=csr_matrix(np.diag(np.arange(nb)))
    op=CoupledDVRThermalOperator(bath,final,1,mixed_terms=mixed,**controls)
    exact=np.kron(bath.toarray(),np.eye(2))+np.kron(np.eye(nb),final)
    for a,b in mixed:exact+=np.kron(b.toarray(),a)
    np.testing.assert_allclose(op@np.eye(2*nb),exact,atol=1e-12)
    np.testing.assert_allclose(exact,exact.T,atol=1e-12)
    vector=np.arange(2*nb)*(1+2j)
    np.testing.assert_allclose(op@vector,exact@vector,atol=1e-11)
    # Independent ladder definition checks the imaginary momentum sign.
    im,_=weighted_linear_thermal_operator([1.,0.],weights,budget,momentum=True,**controls)
    states=_occupations(np.array(weights,np.int64),budget,_counts(np.array(weights,np.int64),budget))
    index={tuple(s):i for i,s in enumerate(states)}
    assert im[index[(1,0)],index[(0,0)]]==pytest.approx(1/np.sqrt(2))
    assert im[index[(0,0)],index[(1,0)]]==pytest.approx(-1/np.sqrt(2))
    packet['initial_potential_cross_cm'][0][0][1]=1.
    with pytest.raises(ValueError,match='zero initial cross'):
        _mixed_dvr_operators(packet,np.eye(2),np.array([700.]),np.zeros(1),np.array([.04]),weights,budget,controls)


def test_joint_transport_and_nonpositive_kinetic_fields_are_not_repaired():
    r=request();r['quadratic_fields']['geometry_id']='other'
    with pytest.raises(ValueError,match='qualified reference'):run_extended_thermal_workflow(r)
    r=request();r['quadratic_fields']['kinetic_cm'][0][0][0]=-700.
    with pytest.raises(ValueError,match='positive kinetic'):run_extended_thermal_workflow(r)
    r=request();r['quadratic_fields']['potential_cm'][0][0][0]=-700.
    with pytest.raises(ValueError,match='unbounded SAM'):run_extended_thermal_workflow(r)


def test_v3_pure_dvr_limit_preserves_the_existing_thermal_trace():
    r=request();r.update(frequencies_cm=[],initial_gradient_cm=[],diagonal_gradients_cm=[],
        coordinate_map_bohr=[[],[],[]],couplings=[],nuclear_model='AH_quadratic+DVR')
    r['optical']['derivatives_au']=[];r['optical']['representation']='diabatic'
    r['quadratic_fields'].update(pes_model='AH',potential_cm=[[],[]],kinetic_cm=[[],[]])
    r['motion_partition']=dict(all_quantum_modes=['lam'],harmonic_bath_modes=[],dvr_modes=['lam'])
    r['controls'].update(weights=[],budgets=[0,1],initial_dvr_levels=2)
    ref=r['reference'];mu=np.zeros((2,3,2,2));mu[0,0]=np.eye(2);mu[1,1]=.5*np.eye(2)
    r['dvr']=dict(coordinate_basis_id=ref['coordinate_basis_id'],geometry_id=ref['geometry_id'],
        electronic_gauge_id=ref['electronic_gauge_id'],coefficient_basis_id='qualified-DVR-basis',
        initial_hamiltonian_cm=np.diag([0.,400.]).tolist(),
        final_hamiltonian_cm=np.diag([25000.,25400.,26000.,26400.]).tolist(),
        dipole_operators_au=mu.tolist(),electronic_origins_included=True,
        initial_reference_model='shared_S0_path_frozen_SAM',source_fit_sha256='2'*64,
        qualification={k:'PASS' for k in ['fit','kinetic','basis','domain','operator_partition']},
        sam_mixed_terms=dict(potential_cm=[],momentum_imag_cm=[],
            initial_potential_cross_cm=np.zeros((0,2,2)).tolist(),
            initial_momentum_imag_cross_cm=np.zeros((0,2,2)).tolist()))
    a=run_extended_thermal_workflow(r)
    assert a['status']=='basis_quadrature_and_thermal_checks_passed'
    grid=np.array(r['controls']['grid_cm']);expected=np.zeros(len(grid))
    for energy,strength in [(25000.,1.),(26000.,.25)]:
        expected+=strength*np.exp(-.5*((grid-energy)/50.)**2)/(50.*np.sqrt(2*np.pi))
    np.testing.assert_allclose(a['density_au2_per_cm'],expected,atol=1e-12)
