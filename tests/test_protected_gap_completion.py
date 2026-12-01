import numpy as np
import pytest
from matrix_architect.positive_completion import ProtectedGapCompletion


def fixture():
    return ProtectedGapCompletion([
        dict(indices=[0,1],centers=[[0.,0.],[1.,1.]],length=[.2,.3]),
        dict(indices=[2],centers=[[.4]],length=[.15])],.003)


def test_gap_protects_points_and_entire_retained_coordinate_subspaces():
    field=fixture()
    # A protected coordinate block vanishes for every value of other blocks.
    x=np.array([[0.,0.,-.7],[1.,1.,.8],[.2,-.3,.4],[.8,.6,.4]])
    np.testing.assert_array_equal(field.energy_values(x,np.ones(4)),0.)
    step=1e-4
    for j in range(3):
        d=np.eye(3)[j]*step
        ep=field.energy_values(x+d,np.ones(4));em=field.energy_values(x-d,np.ones(4))
        np.testing.assert_allclose((ep-em)/(2*step),0.,atol=1e-10)
        np.testing.assert_allclose((ep+em)/step**2,0.,atol=2e-6)


def test_gap_has_positive_global_support_and_portable_parameters():
    field=fixture();x=np.random.default_rng(46).normal(size=(200,3));amp=np.linspace(0.,1.,200)
    basis=field.basis_values(x)
    assert np.all(basis>0.) and np.all(basis<=1.)
    e=field.energy_values(x,amp)
    assert np.all(e>=0.) and np.all(e<=field.coefficient*amp)
    np.testing.assert_array_equal(ProtectedGapCompletion.from_dict(field.to_dict()).energy_values(x,amp),e)
    with pytest.raises(ValueError):field.energy_values(x,-amp)
    with pytest.raises(ValueError):ProtectedGapCompletion(field.to_dict()['groups'],-1.)


def test_harmonic_protection_does_not_shrink_exponentially_with_reference_count():
    block=dict(indices=[0],centers=[[0.]]*40,length=[1.])
    field=ProtectedGapCompletion([block],1.)
    x=np.array([[.5],[1.]])
    expected=(-np.expm1(-x[:,0]**2))**2
    np.testing.assert_allclose(field.basis_values(x),expected,rtol=1e-14)
    legacy=dict(schema='matrix.architect.protected_gap_completion.v1',groups=[block],coefficient=1.)
    np.testing.assert_allclose(ProtectedGapCompletion.from_dict(legacy).basis_values(x),expected**40)



def test_protection_is_released_outside_the_acquired_reference_interval():
    field=fixture()
    z=np.array([[0.,0.,-.7],[0.,0.,-.7]])
    protection=np.array([[1.,1.],[0.,1.]])
    values=field.basis_values(z,protection)
    assert values[0]==0. and values[1]>0.
    np.testing.assert_allclose(field.energy_values(z,np.ones(2),protection),field.coefficient*values)
    with pytest.raises(ValueError):field.basis_values(z,np.full((2,2),-1.))


def test_shape_reference_permits_measured_downhill_force_without_changing_energy():
    from matrix_architect.positive_completion import ForceCompatibleLowerEnvelope
    z=np.array([[0.],[1.],[3.]])
    dz=np.ones((3,1,1));y=np.array([[-.01,.002],[-.005,-.001],[.02,.01]])
    prior=ForceCompatibleLowerEnvelope.from_retained_jets(z,dz,y,np.ones(1))
    h=1e-5
    assert prior.values(np.array([[-h]]))[0]<prior.floor
    assert prior.values(np.array([[h]]))[0]==prior.floor
    assert abs((prior.values(np.array([[-h]]))[0]-prior.floor)/(-h)-.002)<1e-9
    assert prior.values(np.array([[20.]]))[0]==prior.floor
    np.testing.assert_allclose(ForceCompatibleLowerEnvelope.from_dict(prior.to_dict()).values(z),prior.values(z))


def test_sixth_order_gap_preserves_local_fourth_order_response():
    field=ProtectedGapCompletion([dict(indices=[0],centers=[[0.]],length=[1.])],.01,gap_power=3)
    h=np.array([[.001],[.0005]])
    energy=field.energy_values(h,np.ones(2))
    np.testing.assert_allclose(energy[0]/energy[1],64.,rtol=2e-6)
    np.testing.assert_array_equal(ProtectedGapCompletion.from_dict(field.to_dict()).energy_values(h,np.ones(2)),energy)
    old=dict(schema='matrix.architect.protected_gap_completion.v2',groups=field.to_dict()['groups'],coefficient=.01,aggregation='harmonic-2')
    np.testing.assert_allclose(ProtectedGapCompletion.from_dict(old).energy_values(h,np.ones(2)),.01*(-np.expm1(-h[:,0]**2))**2)


def test_localized_deficit_does_not_add_a_constant_angular_barrier():
    from matrix_architect.positive_completion import ForceCompatibleLowerEnvelope
    prior = ForceCompatibleLowerEnvelope([[0.]], [-.01], [[.002]], [1.], [1.], -.0101, .0001)
    z = np.linspace(-2., 2., 301)[:, None]
    width = 1e-5
    lower = prior.smooth_values(z, width)
    assert np.all(lower <= prior.values(z) + 1e-15)
    base = lower + .003
    correction = width * np.logaddexp(0., (lower-base)/width)
    assert np.max(correction) < 1e-100
    base = lower - .003
    correction = width * np.logaddexp(0., (lower-base)/width)
    np.testing.assert_allclose(correction, .003, atol=1e-15)
    gap = ProtectedGapCompletion([dict(indices=[0], centers=[[0.]], length=[1.])], 1., gap_power=3)
    h = np.array([[.001], [.0005]])
    correction = gap.energy_values(h, np.ones(2)) * .003
    np.testing.assert_allclose(correction[0]/correction[1], 64., rtol=2e-6)
    with pytest.raises(ValueError): prior.smooth_values(z, 0.)
