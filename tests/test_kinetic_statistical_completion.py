"""Constrained TS metrics and positive convolutions used by complete rates."""
import numpy as np
import pytest
from scipy.linalg import null_space
from matrix_trinity.curvilinear_vpt2 import sonic_rovibrational_metric
from matrix_rovib.statistical_convolution import convolve_discrete_measure


def geometry():
    xyz=np.array([[0.,0.,0.],[2.3,0.,0.],[-1.1,1.8,0.],[-1.1,-1.8,0.]])
    masses=np.array([12.,16.,1.,1.]);roots=np.repeat(np.sqrt(masses),3)
    xyz-=np.average(xyz,axis=0,weights=masses)
    rows=[np.tile(axis,4)*roots for axis in np.eye(3)]
    rows +=[(np.cross(axis,xyz)*np.sqrt(masses[:,None])).ravel() for axis in np.eye(3)]
    L=null_space(np.column_stack(rows).T)/roots[:,None]
    return xyz,masses,L


def test_constrained_metric_is_inverse_of_constrained_covariant_block():
    xyz,masses,L=geometry()
    full=sonic_rovibrational_metric(lambda s:xyz+(L@s).reshape(4,3),np.zeros(6),masses)
    constrained=sonic_rovibrational_metric(lambda s:xyz+(L[:,1:]@s).reshape(4,3),
        np.zeros(5),masses,constrained_vibrational_dof=1)
    # Constrain the coordinate before inversion; slicing contravariant G would
    # instead eliminate its conjugate momentum away from Eckart equilibrium.
    expected=np.linalg.inv(np.linalg.inv(full)[1:,1:])
    np.testing.assert_allclose(constrained,expected,atol=1e-10,rtol=1e-10)


@pytest.mark.parametrize('constraint',[None,True,-1,.5])
def test_constrained_metric_requires_an_explicit_integer_rank(constraint):
    xyz,masses,L=geometry()
    with pytest.raises(ValueError):sonic_rovibrational_metric(
        lambda s:xyz+(L[:,1:]@s).reshape(4,3),np.zeros(5),masses,
        constrained_vibrational_dof=constraint)


def test_five_mode_TS_metric_is_not_accepted_as_a_full_minimum():
    xyz,masses,L=geometry()
    with pytest.raises(ValueError):sonic_rovibrational_metric(
        lambda s:xyz+(L[:,1:]@s).reshape(4,3),np.zeros(5),masses)


def test_positive_spectral_convolution_preserves_deep_tunneling_dynamic_range():
    measure=np.zeros(100);measure[10]=1e-100;measure[90]=1e10
    result=convolve_discrete_measure(measure,1.,[0.,2.5],[1.,3.],algorithm='positive_direct')
    assert np.all(result[:10]==0)
    assert result[10]==1e-100
    assert result[12]==1.5e-100 and result[13]==1.5e-100
    assert result[90]==1e10
    assert np.all(result>=0)


def test_positive_and_fft_agree_when_measure_has_modest_dynamic_range():
    x=np.arange(20,dtype=float)
    exact=convolve_discrete_measure(x,1.,[0.,2.5,7.],[1.,3.,2.],algorithm='positive_direct')
    fft=convolve_discrete_measure(x,1.,[0.,2.5,7.],[1.,3.,2.])
    np.testing.assert_allclose(exact,fft,atol=1e-13)


def test_shared_public_exports_and_complex_measure_rejection():
    from matrix_rovib import convolve_discrete_measure as public
    from matrix_rovib.api import convolve_discrete_measure as api
    from matrix_kinetics import miller_hdc_frozen_observables
    from matrix_kinetics.advanced_tunneling import miller_hdc_frozen_observables as owner
    assert public is api is convolve_discrete_measure
    assert miller_hdc_frozen_observables is owner
    with pytest.raises(ValueError):public([1.+1j],1.,[0.],[1.])
