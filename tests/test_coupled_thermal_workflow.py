"""Independent physical limits and real KeyMaker dispatch for thermal LVC."""
from copy import deepcopy
import json
import numpy as np
import pytest
from matrix_trinity.coupled_thermal_workflow import run_coupled_thermal_workflow
from matrix_trinity.thermofield_lvc import analytic_harmonic_fc_profile


def request():
    ref = dict(coordinate_basis_id='esalc-oscillator', geometry_id='S0',
        electronic_gauge_id='joint-CAS-optical', electronic_state_labels=['a', 'b'],
        joint_phase_qualification='PASS', source_sha256={'field': '1'*64})
    return dict(schema='matrix.trinity.coupled_thermal_request.v1', reference=ref,
        operator='FC', nuclear_model='harmonic_LVC', frequencies_cm=[700.],
        origins_cm=[25000., 26000.], diagonal_gradients_cm=[[130., -80.]],
        initial_gradient_cm=[13.], transition_dipoles_au=[[1.,0.,0.],[0.,.5,0.]],
        cas_energies_hartree=[-100., -99.94], coordinate_map_bohr=[[.2],[0.],[0.]],
        couplings=[dict(states=['a','b'], coordinate_basis_id=ref['coordinate_basis_id'],
            geometry_id=ref['geometry_id'], electronic_gauge_id=ref['electronic_gauge_id'],
            phase_sign=1, response={'energy_weighted_cartesian_hartree_per_bohr': [[.002,0.,0.]]})],
        temperature_K=300., controls=dict(grid_cm=np.arange(23500.,27501.,10.).tolist(),
            sigma_cm=50., weights=[1,1], budgets=[6,8], maximum_states=10000,
            maximum_bytes=10*1024**2, maximum_steps=240, checkpoint_steps=16,
            relative_l1_tolerance=1e-8, basis_relative_l1_tolerance=1e-5,
            reduce_components=True))


def test_uncoupled_limit_matches_independent_analytic_thermal_trace():
    r=request();r['couplings']=[]
    result=run_coupled_thermal_workflow(r)
    exact=analytic_harmonic_fc_profile([700.],[25000.,26000.],np.array([[130.,-80.]]),
        [13.],[1.,.25],300.,r['controls']['grid_cm'],sigma_cm=50.)
    np.testing.assert_allclose(result['density_au2_per_cm'],exact,atol=2e-8,rtol=0)
    assert result['status']=='basis_and_quadrature_checks_passed'
    assert result['photon_energy_factor_applied'] is False


def test_mc_gap_scales_response_and_joint_phase_reversal_preserves_spectrum():
    r=request();a=run_coupled_thermal_workflow(r)
    expected=1000./.06*.002*.2
    assert a['linear_couplings_cm'][0][0][1] == pytest.approx(expected)
    r['couplings'][0]['phase_sign']=-1
    r['transition_dipoles_au'][1]=[0.,-.5,0.]
    b=run_coupled_thermal_workflow(r)
    np.testing.assert_allclose(a['density_au2_per_cm'],b['density_au2_per_cm'],atol=2e-11)
    assert len(a['convergence'])==2


def test_completed_native_response_log_is_read_with_its_fingerprint(tmp_path):
    import hashlib
    r=request();p=tmp_path/'response.log'
    p.write_text('10/10=101005,28=2/3;\nDerivative Coupling\n 0.002000000 0.000000000 0.000000000\nNormal termination of Gaussian DV\n')
    r['couplings'][0]['response']=dict(native_log=str(p),native_iop10=101005,
        selected_state=2,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    a=run_coupled_thermal_workflow(r)
    assert a['linear_couplings_cm'][0][0][1]==pytest.approx(1000./.06*.002*.2)
    p.write_text(p.read_text()+'changed\n')
    with pytest.raises(ValueError,match='fingerprint'):run_coupled_thermal_workflow(r)


@pytest.mark.parametrize('change,message',[
    (lambda r:r.update(operator='FCHT'),'HT/DVR'),
    (lambda r:r['reference'].update(joint_phase_qualification='pending'),'phases'),
    (lambda r:r['couplings'][0].update(geometry_id='other'),'frame/gauge'),
    (lambda r:r.update(cas_energies_hartree=[-100.,-100.]),'nondegenerate'),
    (lambda r:r['controls'].update(budgets=[8,6]),'increasing'),
    (lambda r:r['controls'].update(weights=[1.5,1]),'integer weights'),
    (lambda r:r['controls'].update(extra_hidden_default=True),'required fields'),
])
def test_incomplete_or_inconsistent_requests_fail_before_spectrum(change,message):
    r=request();change(r)
    with pytest.raises(ValueError,match=message):run_coupled_thermal_workflow(r)


def test_single_budget_reports_pending_and_memory_guard_is_preserved():
    r=request();r['controls']['budgets']=[6]
    assert run_coupled_thermal_workflow(r)['status']=='basis_convergence_pending'
    r['controls']['maximum_bytes']=1
    with pytest.raises(MemoryError):run_coupled_thermal_workflow(r)


def test_keymaker_registered_route_runs_actual_owner(tmp_path):
    from matrix_gui.keymaker_cli import run
    from matrix_core import resolve_keymaker_protocol
    r=request();p=tmp_path/'input.json';out=tmp_path/'output.json';p.write_text(json.dumps(r))
    assert run(['--coupled-thermal-vibronic',str(p),'--coupled-thermal-output',str(out)])==0
    d=json.loads(out.read_text());protocol=resolve_keymaker_protocol('sati-coupled-thermal-vibronic.v1')
    assert d['keymaker_protocol_sha256']==protocol.sha256
    assert d['status']=='basis_and_quadrature_checks_passed'
    assert protocol.owner_api=='matrix_trinity.coupled_thermal_workflow'


def test_real_imaginary_curvature_is_not_repaired():
    r=request();r['frequencies_cm']=[-700.]
    with pytest.raises(ValueError,match='positive'):run_coupled_thermal_workflow(r)
