from copy import deepcopy
import hashlib,json
import numpy as np
import pytest
from test_coupled_minimum_thermal import minimum
from matrix_trinity.coupled_extended_workflow import run_extended_thermal_workflow
from matrix_trinity.independent_reference_workflow import run_independent_reference_workflow


def reference_request():
    base=minimum('AH');base['quadratic_fields']['representation']='adiabatic'
    base['optical']['representation']='adiabatic'
    base['controls']['budgets']=[8,16,24,32]
    reference=deepcopy(base);reference['couplings']=[]
    exact=run_extended_thermal_workflow(reference)
    digest=hashlib.sha256(json.dumps(base,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return dict(schema='matrix.trinity.coupled_thermal_request.v18',base_request=base,
        basis='independent_surface_eigenstates_exact_auxiliary_sectors',
        independent_reference=dict(source_request_sha256=digest,qualification='PASS',all_electronic_states_included=True,
            relative_l1_time_step_change=0.,density_au2_per_cm=exact['density_au2_per_cm']))


@pytest.mark.parametrize('completed',[False,True])
def test_reference_workflow_preserves_same_hamiltonian_and_checkpoints(tmp_path,completed):
    request=reference_request()
    if completed:request.update(schema='matrix.trinity.coupled_thermal_request.v19',basis='independent_surface_eigenstates_exact_optical_union')
    result=run_independent_reference_workflow(request,checkpoint_directory=tmp_path)
    assert result['status']=='REFERENCE_CORRECTION_CONVERGED'
    assert result['source_complete'] and result['same_auxiliary_states'] and not result['DVR_included']
    old=run_extended_thermal_workflow(request['base_request'])
    grid=np.asarray(request['base_request']['controls']['grid_cm'])
    assert np.trapezoid(abs(np.asarray(result['coupled_density'])-old['density_au2_per_cm']),grid)<1e-5
    events=[]
    again=run_independent_reference_workflow(request,checkpoint_directory=tmp_path,status_callback=events.append)
    np.testing.assert_array_equal(result['coupled_density'],again['coupled_density'])
    assert any(e['status']=='REFERENCE_BASIS_REUSED' for e in events)


def test_reference_must_include_exactly_same_inputs():
    request=reference_request();request['base_request']['origins_cm'][0]+=1.
    with pytest.raises(ValueError,match='same complete'):run_independent_reference_workflow(request)


def test_keymaker_dispatches_completed_reference_and_checkpoints(tmp_path):
    from matrix_gui.keymaker_cli import run
    from matrix_core import resolve_keymaker_protocol
    request=reference_request();request.update(schema='matrix.trinity.coupled_thermal_request.v19',basis='independent_surface_eigenstates_exact_optical_union')
    source=tmp_path/'request.json';result=tmp_path/'result.json';source.write_text(json.dumps(request))
    assert run(['--coupled-thermal-vibronic',str(source),'--coupled-thermal-output',str(result),'--coupled-thermal-checkpoints',str(tmp_path/'cache')])==0
    output=json.loads(result.read_text());protocol=resolve_keymaker_protocol('sati-coupled-thermal-vibronic.v19')
    assert output['status']=='REFERENCE_CORRECTION_CONVERGED'
    assert output['keymaker_protocol_sha256']==protocol.sha256
