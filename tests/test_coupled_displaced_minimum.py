"""The restart changes the basis, not the AS/AH Hamiltonian or FC/HT source."""
from copy import deepcopy
import numpy as np
import pytest
from test_coupled_minimum_thermal import minimum
from matrix_trinity.coupled_extended_workflow import run_extended_thermal_workflow


@pytest.mark.parametrize('model',['AS','AH'])
def test_displaced_restart_matches_existing_quadratic_profile(model,tmp_path):
    r=minimum(model)
    expected=run_extended_thermal_workflow(r)
    r['schema']='matrix.trinity.coupled_thermal_request.v17'
    r['state_basis']=dict(type='state_displaced',centre_rule='initial_harmonic_force_balance',source_completion='exact_optical_residuals')
    actual=run_extended_thermal_workflow(r,checkpoint_directory=tmp_path)
    grid=np.array(r['controls']['grid_cm'])
    error=np.trapezoid(abs(np.array(actual['density_au2_per_cm'])-expected['density_au2_per_cm']),grid)
    assert error<1e-6
    for record in actual['convergence']:
        audit=record['source_and_thermal_audit']['optical_source_completion']
        assert not audit['hamiltonian_changed'] and not audit['source_normalization_changed']
        assert audit['relative_source_strength_omission']<1e-12
    assert actual['motion_partition']['dvr_modes']==[]
    assert actual['temperature_K']==300.
    events=[]
    reused=run_extended_thermal_workflow(r,checkpoint_directory=tmp_path,status_callback=events.append)
    np.testing.assert_array_equal(reused['density_au2_per_cm'],actual['density_au2_per_cm'])
    assert any(e.get('checkpoint_reused') for e in events)
