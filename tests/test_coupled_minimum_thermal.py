"""AS/AH without DVR retain the established quadratic and optical owners."""
from copy import deepcopy
import numpy as np
import pytest
from test_coupled_extended_workflow import extended
from matrix_trinity.coupled_extended_workflow import run_extended_thermal_workflow


def minimum(model):
    r=extended();r.update(schema='matrix.trinity.coupled_thermal_request.v16',
        operator='FCHT',nuclear_model=model+'_quadratic',final_curvature_policy='require_positive')
    r['optical']['derivatives_au']=[[[.04,.02,0.],[.03,-.05,0.]]]
    r['quadratic_fields']=dict(pes_model=model,potential_cm=[[[700.]],[[700.]]],
        kinetic_cm=[[[700.]],[[700.]]],representation='diabatic',
        coordinate_basis_id=r['reference']['coordinate_basis_id'],
        geometry_id=r['reference']['geometry_id'],joint_transport_qualification='PASS')
    return r


@pytest.mark.parametrize('model',['AS','AH'])
def test_minimum_owner_matches_existing_full_quadratic_owner(model,tmp_path):
    r=minimum(model);old=deepcopy(r)
    old['schema']='matrix.trinity.coupled_thermal_request.v3';old.pop('final_curvature_policy')
    old['nuclear_model']='AH_quadratic';old['quadratic_fields']['pes_model']='AH'
    expected=run_extended_thermal_workflow(old)
    first=run_extended_thermal_workflow(r,checkpoint_directory=tmp_path)
    events=[]
    second=run_extended_thermal_workflow(r,checkpoint_directory=tmp_path,status_callback=events.append)
    np.testing.assert_allclose(first['density_au2_per_cm'],expected['density_au2_per_cm'],atol=1e-12)
    np.testing.assert_array_equal(second['density_au2_per_cm'],first['density_au2_per_cm'])
    assert first['nuclear_model']==model+'_quadratic'
    assert first['motion_partition']['dvr_modes']==[]
    assert any(e.get('checkpoint_reused') for e in events)


def test_no_dvr_profile_fails_before_operator_assembly():
    r=minimum('AH');r['dvr']={}
    with pytest.raises(ValueError,match='no DVR'):run_extended_thermal_workflow(r)


def test_registered_minimum_owner_is_explicit():
    from matrix_core import resolve_keymaker_protocol
    p=resolve_keymaker_protocol('sati-coupled-thermal-vibronic.v16')
    assert p.owner_api=='matrix_trinity.coupled_extended_workflow'
    assert p.action=='run_extended_thermal_workflow'
