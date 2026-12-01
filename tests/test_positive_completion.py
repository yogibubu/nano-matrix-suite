"""Independent derivative, positivity and retained-jet checks for completion."""
import numpy as np
import pytest

from matrix_architect.positive_completion import CompactPositiveCompletion, fit_positive_completion
from matrix_architect.capture_batch import capture_descriptors


def test_positive_completion_preserves_retained_neighbourhoods_and_fits_bounds():
    z = np.array([[-.2], [0.], [.25]])
    base = np.array([-.02, -.03, -.017])
    model, report = fit_positive_completion(z, np.ones(3), base,
        np.full(3, -.01), protected_descriptors=[[-1.], [1.]], length=[1.])
    assert report['constraint_pass'] and report['protected_values_unchanged']
    assert report['electronic_observations_added'] == 0
    assert np.all(base + model.energy_values(z, np.ones(3)) >= -.01-1e-9)
    protected = np.array([[-1.], [1.]])
    value = model.directional_jets(protected, np.ones((2,1,1)), np.ones(2), np.ones((2,1)))
    np.testing.assert_array_equal(value, 0.)
    probe = np.linspace(-3.,3.,301)[:,None]
    assert np.all(model.energy_values(probe, np.ones(len(probe))) >= 0)


def test_completion_gradient_includes_radial_product_rule():
    model = CompactPositiveCompletion([[.1,-.2],[-.4,.3]], [.9,.7], [.03,.02], length=[.7,1.1])
    z = np.array([[.2,.1], [-.2,.3], [.7,-.3]])
    directions = np.array([[[.3,-.5],[.4,.2]]]*3)
    a = 1 + np.sum(z*z,axis=1)
    da = 2*np.einsum('ni,nki->nk',z,directions)
    actual = model.directional_jets(z,directions,a,da)
    for k in range(2):
        h=1e-6
        plus,minus=z+h*directions[:,k],z-h*directions[:,k]
        numeric=(model.energy_values(plus,1+np.sum(plus*plus,axis=1))
                 -model.energy_values(minus,1+np.sum(minus*minus,axis=1)))/(2*h)
        np.testing.assert_allclose(actual[:,k+1],numeric,rtol=2e-8,atol=1e-11)
    restored=CompactPositiveCompletion.from_dict(model.to_dict())
    np.testing.assert_array_equal(restored.energy_values(z,a),model.energy_values(z,a))
    np.testing.assert_allclose(restored.energy_values(z,a),actual[:,0],atol=5e-17,rtol=1e-15)


def test_compact_boundary_is_twice_continuously_differentiable():
    model=CompactPositiveCompletion([[0.]], [1.], [.1], length=1.)
    z=np.array([[1.], [1.+1e-7]])
    np.testing.assert_array_equal(model.directional_jets(z,np.ones((2,1,1)),np.ones(2),np.zeros((2,1))),0.)
    h=1e-4
    f=model.energy_values(np.array([[1.-h],[1.],[1.+h]]),np.ones(3))
    assert abs((f[0]-2*f[1]+f[2])/h**2)<1e-7


def test_shape_constraints_cannot_change_a_protected_observation():
    with pytest.raises(ValueError,match='conflicts'):
        fit_positive_completion([[0.]], [1.], [-.1], [-.01],
            protected_descriptors=[[0.]], length=1.)
    with pytest.raises(ValueError,match='nonnegative'):
        CompactPositiveCompletion([[0.]], [1.], [-1.], length=1.)


def test_refinement_never_removes_previously_established_repulsion():
    first,_=fit_positive_completion([[-.4]], [1.], [-.1], [-.01],
        protected_descriptors=[[-1.],[1.]],length=1.)
    second,report=fit_positive_completion([[.4]], [1.], [-.15], [-.01],
        protected_descriptors=[[-1.],[1.]],length=1.,previous=first)
    z=np.linspace(-2.,2.,401)[:,None]
    assert report['previous_repulsion_preserved']
    assert np.all(second.energy_values(z,np.ones(len(z)))
                  >= first.energy_values(z,np.ones(len(z)))-1e-15)


def test_declared_inverse_twelfth_envelope_does_not_change_c6():
    model=CompactPositiveCompletion([[0.]], [1.], [.1], length=1.)
    radius=np.array([20.,40.,80.])
    energy=model.energy_values(np.zeros((3,1)),radius**-12)
    np.testing.assert_allclose(energy*radius**12,.1)
    assert (energy*radius**6)[-1] < (energy*radius**6)[0]/1000


def test_frozen_field_adds_angular_and_radial_owners_without_changing_base():
    from matrix_architect.capture_batch import FrozenCaptureInteraction
    from matrix_architect.partitioned_residual import ResidualJets, PartitionedResidualFit
    x=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[2.,1.,.7],[2.5,1.2,1.3]]])
    record=dict(schema='matrix.architect.frozen_capture_energy.v1',atom_count=5,
        angular_frame_atoms=[0,1,2,3,4],angular_distance_pairs=[[0,4],[1,4]],
        envelope_pair=[0,3],site_recipes=[],reference_charges=[0.]*5,
        site_widths_bohr=[1.]*5,site_fragments=[0,0,0,1,1],
        charge_channels=[[0,1]],channel_radii_bohr=[1.],site_bias_hartree=[0.]*5,
        channel_hardness_hartree=[1.],hydrogen_bonds=[],relative_models=[],
        angular_monomials=[[0]],repulsion_angular_parameters=[0.],
        pair_atoms=[[0,3]],pair_groups=[0],repulsion_coefficients=[[0.],[0.]],
        c6_coefficients=[0.],attachment_pairs=[[0,3]],contact_length_angstrom=1.,switch_width=1.)
    z,env=capture_descriptors(x,record)
    jets=ResidualJets(z,np.zeros((1,1,7)),np.ones((1,1)),np.zeros((1,1,1)))
    record['residual']=PartitionedResidualFit(jets,np.zeros((1,2)),length=np.ones(7),noise=1e-4).to_dict()
    original=FrozenCaptureInteraction(record)
    a=CompactPositiveCompletion(z[:,:2],[1.],[.03],length=1.)
    b=CompactPositiveCompletion(z[:,5:],[1.],[.02],length=1.)
    record['repulsive_completions']=[dict(field=a.to_dict(),descriptor_indices=[0,1],envelope_power=2),
        dict(field=b.to_dict(),descriptor_indices=[5,6],envelope_power=3)]
    revised=FrozenCaptureInteraction(record)
    expected=a.energy_values(z[:,:2],env**2)+b.energy_values(z[:,5:],env**3)
    np.testing.assert_allclose(revised(x)-original(x),expected,atol=1e-16)
    np.testing.assert_array_equal(original(x),0.)
    assert original.potential_id!=revised.potential_id
    assert original.implementation_id==revised.implementation_id


def test_field_identity_tracks_implementation_even_for_identical_parameters(monkeypatch):
    import scipy
    from matrix_architect.capture_batch import capture_implementation_identity
    first=capture_implementation_identity()
    with monkeypatch.context() as context:
        context.setattr(scipy,'__version__',scipy.__version__+'-different-runtime')
        assert capture_implementation_identity()!=first
    assert capture_implementation_identity()==first


def test_shared_descriptor_expression_is_rigidly_invariant_and_differentiable():
    torch=pytest.importorskip('torch')
    from scipy.spatial.transform import Rotation
    x=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[2.,1.,.7],[2.5,1.2,1.3]]])
    record=dict(angular_frame_atoms=[0,1,2,3,4],angular_distance_pairs=[[0,4]],envelope_pair=[0,3])
    z,e=capture_descriptors(x,record)
    rotation=Rotation.from_rotvec([.2,-.4,.7]).as_matrix()
    zz,ee=capture_descriptors(x@rotation.T+[2.,-.4,1.],record)
    np.testing.assert_allclose(zz,z,atol=1e-15)
    np.testing.assert_allclose(ee,e,atol=1e-15)
    t=torch.tensor(x,dtype=torch.float64,requires_grad=True)
    tz,te=capture_descriptors(t,record,
        unit=lambda a:a/torch.linalg.vector_norm(a,dim=-1)[:,None],
        stack=lambda a,axis:torch.stack(a,dim=axis))
    np.testing.assert_allclose(tz.detach(),z,atol=1e-15)
    np.testing.assert_allclose(te.detach(),e,atol=1e-15)
    direction=np.arange(x.size).reshape(x.shape)*.03
    derivative=torch.autograd.grad(tz.sum()+te.sum(),t)[0].detach().numpy()
    h=1e-6
    zp,ep=capture_descriptors(x+h*direction,record)
    zm,em=capture_descriptors(x-h*direction,record)
    numeric=(zp.sum()+ep.sum()-zm.sum()-em.sum())/(2*h)
    assert np.sum(derivative*direction)==pytest.approx(numeric,abs=5e-10)
