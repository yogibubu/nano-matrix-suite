import numpy as np
import pytest
from matrix_trinity.thermal_basis_plan import quadratic_thermal_basis_plan
from matrix_trinity.thermofield_lvc import thermofield_parameters


def fields():
    initial=dict(frequencies_cm=[400.,1000.],linear_cm=[0.,0.])
    g=np.zeros((2,2,2));g[:,0,1]=g[:,1,0]=[120.,.01]
    final=dict(linear_couplings_cm=g,potential_cm=[np.diag([400.,1000.])]*2,
               kinetic_cm=[np.diag([400.,1000.])]*2)
    optical=dict(sam_derivatives_au=np.zeros((2,2,3)),dvr_dipoles_au=np.ones((2,3,2,2)))
    return initial,final,optical


def test_fc_lvc_limit_reproduces_existing_priorities_without_dropping_modes():
    i,f,o=fields();a=quadratic_thermal_basis_plan(i,f,o,300.)
    ft,_,gt,_=thermofield_parameters(i['frequencies_cm'],np.zeros((2,2)),
        f['linear_couplings_cm'],i['linear_cm'],300.)
    importance=np.sum(gt**2,axis=(1,2))/ft**2
    expected=np.maximum(1,np.minimum(32,np.rint(1-3*np.log10(np.maximum(importance,1.e-30))).astype(int)))
    np.testing.assert_array_equal(a['weights'],expected)
    assert len(a['weights'])==4 and a['coordinates_removed']==0


def test_quadratic_and_ht_terms_raise_priority_even_without_linear_coupling():
    i,f,o=fields();f['linear_couplings_cm'][:]=0
    before=quadratic_thermal_basis_plan(i,f,o,300.)
    f['potential_cm']=np.array(f['potential_cm']);f['potential_cm'][0,1,1]=50.
    o['sam_derivatives_au'][0,1,0]=2.
    after=quadratic_thermal_basis_plan(i,f,o,300.)
    assert after['weights'][1]<before['weights'][1]
    assert after['weights'][0]<before['weights'][0]
    assert after['ht_importance'][0]>0 and after['quadratic_importance'][1]>0


def test_invalid_priority_and_optical_inputs_are_rejected():
    i,f,o=fields()
    with pytest.raises(ValueError):quadratic_thermal_basis_plan(i,f,o,300.,maximum_weight=0)
    o['sam_derivatives_au'][0,0,0]=np.nan
    with pytest.raises(ValueError):quadratic_thermal_basis_plan(i,f,o,300.)
