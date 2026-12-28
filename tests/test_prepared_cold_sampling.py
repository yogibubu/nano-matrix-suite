"""Prepared cold correction must reproduce the established resonant constructor."""
from pathlib import Path
import importlib.util
import numpy as np
import pytest
from matrix_trinity import solve_sonic_gvpt2,SonicPropertyDerivatives
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.native_resonant_property import NativeResonantProperty
from tests.test_trinity_resonance_screening import _field


def test_prepared_pole_first_remainder_matches_original_for_mixed_property_rows():
    p=Path(__file__).resolve().parents[1]/'docs/reports/full_source_sampling_20261030/prepared_cold.py'
    if not p.exists():p=Path(__file__).with_name('prepared_cold.py')
    spec=importlib.util.spec_from_file_location('prepared_cold',p);helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    omega=np.array([1000.,2000.]);f3=np.zeros((2,)*3)
    f3[0,0,1]=f3[0,1,0]=f3[1,0,0]=40.
    field=_field(omega,f3,np.zeros((2,)*4));modal=_modalize_sonic_field(field)
    result=solve_sonic_gvpt2(field,resonance_policy='intensity',max_quanta=2,candidate_states=((0,0),(1,0),(0,1),(2,0)))
    first=np.array([[1.,2.],[0.,0.],[1.,2.]])
    second=np.ones((3,2,2))*.1;third=np.ones((3,2,2,2))*.01
    second[2]=0;third[2]=0
    prop=SonicPropertyDerivatives(first,second,third)
    native=NativeResonantProperty.from_gvpt2(result,field,prop,moment_cache_bytes=0)
    initial=np.array([[0,0],[0,0],[0,1]]);final=np.array([[0,1],[1,0],[1,0]])
    expected=native.moments(initial,final)
    native._cold_correction=None
    assert helper.bind_prepared_cold(native,modal,prop)['resonant_fundamentals']>0
    np.testing.assert_array_equal(native.moments(initial,final),expected)
    other_prop=SonicPropertyDerivatives(first,second+1,third+1)
    other=NativeResonantProperty.from_gvpt2(result,field,other_prop,moment_cache_bytes=0)
    expected_other=other.moments(initial,final)
    other._cold_correction=None
    helper.bind_prepared_cold(other,modal,other_prop)
    np.testing.assert_array_equal(other.moments(initial,final),expected_other)
    bad=list(modal);bad[4]=np.ones_like(modal[4])
    with pytest.raises(ValueError,match='zero metric'):helper.bind_prepared_cold(native,bad,prop)
