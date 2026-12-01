"""Observable-only VPT2 replacement: preserve full alpha and mixed terms."""
import numpy as np
import pytest
from matrix_trinity.rectilinear_rovibrational import contract_hybrid_deltavib


def test_model_replacement_keeps_all_molecular_rows_and_does_not_mutate_inputs():
    alpha=np.arange(36,dtype=float).reshape(12,3)/7;before=alpha.copy();model=np.array([-800.,50.,80.]);dvr=np.array([-320.,22.,35.])
    result=contract_hybrid_deltavib(alpha,model_vpt2_mhz=model,additive_dvr_mhz=dvr)
    np.testing.assert_array_equal(alpha,before)
    np.testing.assert_allclose(result['delta_vib_mhz'],-.5*alpha.sum(axis=0)-model+dvr,rtol=0,atol=1e-12)
    assert result['omitted_diagonal_modes']==()


def test_harmonic_replacement_recovers_complete_molecular_vpt2():
    alpha=np.arange(36,dtype=float).reshape(12,3)/9;model=np.array([-800.,50.,80.])
    result=contract_hybrid_deltavib(alpha,model_vpt2_mhz=model,additive_dvr_mhz=model)
    np.testing.assert_allclose(result['delta_vib_mhz'],-.5*alpha.sum(axis=0),rtol=0,atol=1e-12)


def test_double_subtraction_and_implicit_dvr_are_rejected():
    alpha=np.zeros((12,3))
    with pytest.raises(ValueError,match='mutually exclusive'):
        contract_hybrid_deltavib(alpha,omitted_diagonal_modes=(0,2,3),model_vpt2_mhz=np.ones(3),additive_dvr_mhz=np.ones(3))
    with pytest.raises(TypeError):contract_hybrid_deltavib(alpha,model_vpt2_mhz=np.ones(3))


def test_each_isotope_uses_its_explicit_dvr_vector():
    alpha=np.zeros((12,3));model=np.array([-800.,50.,80.]);a=np.array([-320.,22.,35.]);b=np.array([-280.,20.,30.])
    ra=contract_hybrid_deltavib(alpha,model_vpt2_mhz=model,additive_dvr_mhz=a)
    rb=contract_hybrid_deltavib(alpha,model_vpt2_mhz=model,additive_dvr_mhz=b)
    np.testing.assert_allclose(ra['delta_vib_mhz']-rb['delta_vib_mhz'],a-b,rtol=0,atol=1e-12)
