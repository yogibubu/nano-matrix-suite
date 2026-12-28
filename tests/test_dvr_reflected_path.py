import numpy as np
import pytest
from matrix_dvr.field_symmetry import qualify_reflected_path,reflect_cartesian_vibronic_operators


def test_reflection_reduces_thirteen_amplitudes_to_seven_independent_points():
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    row=np.array([[0.,0.,1.],[0.,0.,-.5],[0.,0.,-.5]])
    r=np.diag([1.,1.,-1.]);q=np.linspace(-2.,2.,13)
    result=qualify_reflected_path(xyz,[12.,1.,1.],row,q,r,[0,1,2])
    assert result['independent_indices']==list(range(6,13))
    assert result['dependent_pairs']=={str(i):12-i for i in range(6)}
    assert result['new_QM']==0
    with pytest.raises(ValueError,match='not odd'):
        qualify_reflected_path(xyz,[12.,1.,1.],np.ones_like(row),q,r,[0,1,2])


def test_potential_dipole_and_nac_reflect_with_electronic_and_spatial_parities():
    r=np.diag([1.,1.,-1.]);s=[1.,-1.]
    h=np.array([[1.,.2],[.2,2.]])
    mu=np.array([[1.,2.,3.],[4.,5.,6.]])
    nac=np.arange(12.).reshape(2,2,1,3)
    reflected=reflect_cartesian_vibronic_operators(rotation=r,electronic_parities=s,initial_parity=1,
        potential_cm=h,transition_dipoles=mu,nac_cartesian=nac,atom_permutation=[0])
    assert reflected['potential_cm'][0,1]==-.2
    np.testing.assert_array_equal(reflected['transition_dipoles'],[[1.,2.,-3.],[-4.,-5.,6.]])
    twice=reflect_cartesian_vibronic_operators(rotation=r,electronic_parities=s,initial_parity=1,**reflected,atom_permutation=[0])
    np.testing.assert_array_equal(twice['potential_cm'],h)
    np.testing.assert_array_equal(twice['transition_dipoles'],mu)
    np.testing.assert_array_equal(twice['nac_cartesian'],nac)
