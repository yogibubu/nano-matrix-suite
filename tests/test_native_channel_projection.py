import numpy as np
import pytest
from matrix_kinetics.native_channel_projection import project_native_channels
from matrix_kinetics.coupled_channels import coupled_block_transmission,coupled_channel_transmission


def test_scalar_weak_projection_reproduces_resident_propagation():
    x=np.linspace(-4,4,81);potential=1.2/np.cosh(x)**2
    result=project_native_channels(x,[1.],[[1.]],np.zeros((1,1,1)),
        potential[:,None],np.broadcast_to(np.eye(2),(len(x),1,2,2)),
        np.zeros((len(x),1)),kinetic_prefactor_cm=.5)
    for key in ['maximum_overlap_condition','overlap_normalizer','full_curved_measure_retained','mixed_metric_terms_retained']:
        result.pop(key)
    energy=np.array([.13,.73,1.51,2.13])
    actual=coupled_block_transmission(energies_cm=energy,**result)
    expected=coupled_channel_transmission(x,potential[:,None,None],energy,kinetic_coefficient_cm=.5)
    np.testing.assert_allclose(actual['cumulative_reaction_probability'],expected['cumulative_reaction_probability'],atol=1e-10)
    assert actual['maximum_flux_error']<1e-9


def test_mixed_metric_weak_form_is_positive_and_basis_covariant():
    rng=np.random.default_rng(123);x=np.linspace(-1,1,11)
    f=rng.normal(size=(9,3));df=rng.normal(size=(9,2,3))
    g=np.array([[1.2,.3,-.2],[.3,1.1,.1],[-.2,.1,.9]])
    kwargs=dict(grid=x,quadrature_weights=np.ones(9),potential=np.zeros((11,9)),
        metric=np.broadcast_to(g,(11,9,3,3)),log_volume=np.zeros((11,9)),kinetic_prefactor_cm=.5)
    original=project_native_channels(basis=f,derivatives=df,**kwargs)
    dense=np.zeros((33,33),complex)
    for i in range(11):dense[i*3:i*3+3,i*3:i*3+3]=original['onsite_cm'][i]
    for i in range(10):
        dense[i*3:i*3+3,i*3+3:i*3+6]=original['hopping_cm'][i]
        dense[i*3+3:i*3+6,i*3:i*3+3]=original['hopping_cm'][i].conj().T
    assert np.linalg.eigvalsh(dense).min()>0
    q=np.linalg.qr(rng.normal(size=(3,3)))[0]
    rotated=project_native_channels(basis=f@q,derivatives=df@q,**kwargs)
    np.testing.assert_allclose(rotated['onsite_cm'],q.T@original['onsite_cm']@q,atol=1e-10)
    np.testing.assert_allclose(rotated['hopping_cm'],q.T@original['hopping_cm']@q,atol=1e-10)


def test_negative_quadrature_is_rejected():
    with pytest.raises(ValueError,match='positive quadrature'):
        project_native_channels(np.arange(3.),[-1.],[[1.]],np.zeros((1,1,1)),
            np.zeros((3,1)),np.broadcast_to(np.eye(2),(3,1,2,2)),np.zeros((3,1)),kinetic_prefactor_cm=.5)


def test_site_dependent_basis_transport_is_exactly_covariant():
    rng=np.random.default_rng(172);x=np.linspace(-1,1,9)
    f=rng.normal(size=(7,2));df=rng.normal(size=(7,1,2))
    g=np.array([[1.2,.3],[.3,.8]])
    kwargs=dict(grid=x,quadrature_weights=np.ones(7),potential=np.zeros((9,7)),
        metric=np.broadcast_to(g,(9,7,2,2)),log_volume=np.zeros((9,7)),kinetic_prefactor_cm=.5)
    original=project_native_channels(basis=f,derivatives=df,**kwargs)
    rotations=np.array([[[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]] for t in x])
    moving=project_native_channels(basis=f@rotations,derivatives=df[None]@rotations[:,None],**kwargs)
    np.testing.assert_allclose(moving['onsite_cm'],rotations.swapaxes(1,2)@original['onsite_cm']@rotations,atol=1e-10)
    np.testing.assert_allclose(moving['hopping_cm'],rotations[:-1].swapaxes(1,2)@original['hopping_cm']@rotations[1:],atol=1e-10)
