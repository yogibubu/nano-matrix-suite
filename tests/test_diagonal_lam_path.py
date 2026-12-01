import numpy as np
import pytest
from matrix_trinity.diagonal_lam_path import DiagonalFourierLAMPath
from matrix_dvr.msr import periodic_rotor_levels


def test_constant_path_matches_native_rotor_and_offset():
    coefficients=np.zeros((3,7));coefficients[:,0]=307.;coefficients[:,5]=-300.
    path=DiagonalFourierLAMPath([-.5,0.,.5],coefficients,[2.,2.,2.])
    reference=periodic_rotor_levels(2.,3,600.,basis_size=41)+7.
    for s in [-.5,-.12,0.,.3,.5]:
        result=path.spectrum(s,basis_size=41,angular_grid_size=512)
        np.testing.assert_allclose(result['levels_cm'],reference,atol=1e-9)


def test_anchor_reproduction_and_explicit_boundary_closure():
    c=np.zeros((3,7));c[:,0]=[200.,300.,400.];c[:,5]=-c[:,0]
    path=DiagonalFourierLAMPath([-.5,0.,.5],c,[2.,2.2,2.4])
    with pytest.raises(ValueError,match='boundary'):path.spectrum(.6)
    a=path.spectrum(.5,basis_size=41);b=path.spectrum(.6,basis_size=41,boundary_model='constant')
    np.testing.assert_array_equal(a['levels_cm'],b['levels_cm'])
    assert b['constant_boundary_model_used']
    assert a['moment_amu_A2']==pytest.approx(2.4)


def test_invalid_anchors_and_dense_resolution_rejected():
    with pytest.raises(ValueError):DiagonalFourierLAMPath([0.,0.],np.zeros((2,7)),[2.,2.])
    with pytest.raises(ValueError):DiagonalFourierLAMPath([0.,1.],np.zeros((2,6)),[2.,2.])
    path=DiagonalFourierLAMPath([0.,1.],np.zeros((2,7)),[2.,2.])
    with pytest.raises(ValueError,match='resolve'):path.spectrum(.5,basis_size=121,angular_grid_size=100)
