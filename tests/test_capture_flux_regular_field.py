"""Physical local-field tests for the approved regularity-first protocol."""
from dataclasses import replace
import numpy as np
import pytest
from matrix_engines.exppe_gaussian import BOHR_ANGSTROM
from matrix_kinetics.capture_local_radial import LocalAnalyticRadialInteraction,fit_local_radial_coefficients
from matrix_kinetics.capture_local_orientation import gram_orientation_points
from matrix_kinetics.capture_pes import FragmentAngularGramChart
from test_capture_local_radial import example


def gaussian_example():
    old,x=example()
    model=replace(old,coefficients=np.c_[old.coefficients,np.full(2,1e-5)],
        radial_form='exp-gaussian-powers',reference_angstrom=np.array([3.193,2.886]),
        gaussian_beta_per_angstrom=.5,repulsion_reference_scale=.85)
    return model,x


def test_local_gaussian_field_force_symmetry_and_serialized_replay():
    model,x=gaussian_example();e,g=model.cartesian_energy_gradient(x)
    for i in range(x.size):
        delta=np.zeros(x.size);delta[i]=1e-5*BOHR_ANGSTROM;delta=delta.reshape(x.shape)
        fd=(model((x+delta)[None])[0]-model((x-delta)[None])[0])/2e-5
        np.testing.assert_allclose(fd,g.ravel()[i],atol=2e-10,rtol=2e-6)
    np.testing.assert_allclose(g.sum(0),0.,atol=1e-14)
    np.testing.assert_allclose(np.cross(x,g).sum(0),0.,atol=1e-14)
    restored=LocalAnalyticRadialInteraction.from_dict(model.to_dict())
    assert restored.potential_id==model.potential_id
    np.testing.assert_array_equal(restored.cartesian_energy_gradient(x)[1],g)
    p=[2,1,0,3,4];ep,gp=model.cartesian_energy_gradient(x[p])
    np.testing.assert_allclose(ep,e,atol=1e-15);np.testing.assert_allclose(gp,g[p],atol=1e-14)


def test_gaussian_field_partition_is_independent_of_radial_separation():
    model,x=gaussian_example();a,b=model.chart.fragment_atoms
    direction=x[list(b)].mean(0)-x[list(a)].mean(0);direction/=np.linalg.norm(direction)
    geometries=np.repeat(x[None],4,axis=0)
    geometries[:,list(b)]+=np.array([0.,1.,3.,5.])[:,None,None]*direction
    q,j=model.chart.jets(geometries)
    angular,dangular=gram_orientation_points(q,j,np.ones(q.shape[1]),1+len(a)+len(b),model.radial_extent)
    weights,_=model.partition.partition(angular,dangular)
    np.testing.assert_allclose(weights,np.broadcast_to(weights[:1],weights.shape),atol=2e-15)
    assert np.all(weights>=0);np.testing.assert_allclose(weights.sum(1),1.,atol=1e-15)


def test_gaussian_local_curves_follow_virtual_pivots_conservatively():
    from test_mapped_exppe_gaussian import model_and_geometry
    from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
    base,x=model_and_geometry();r=base.to_dict();r['model']['epsilon_hartree']=[0.];r['model']['hardness_hartree']=None
    electro=MappedExpPEGaussianModel.from_dict(r);chart=FragmentAngularGramChart(((0,1,2),(3,4,5)))
    q,j=chart.jets(x[None]);extent=sum(np.mean(np.sum((x[list(g)]-x[list(g)].mean(0))**2,axis=1)) for g in chart.fragment_atoms)
    center,_=gram_orientation_points(q,j,np.ones(q.shape[1]),7,extent)
    model=LocalAnalyticRadialInteraction(electro,chart,np.repeat(center,2,axis=0),np.ones(2),
        np.array([[6,8],[7,9]]),3.,np.array([[.001,.0002,.0001,.00002]]*2),
        (tuple(range(6)),),extent,np.array([3.04,3.04]),'exp-gaussian-powers',.5,.85)
    _,g=model.cartesian_energy_gradient(x)
    for i in (0,5,10,14):
        delta=np.zeros(x.size);delta[i]=1e-5*BOHR_ANGSTROM;delta=delta.reshape(x.shape)
        fd=(model((x+delta)[None])[0]-model((x-delta)[None])[0])/2e-5
        np.testing.assert_allclose(fd,g.ravel()[i],atol=2e-9,rtol=2e-5)


def test_weighted_native_fit_does_not_force_irrelevant_outlier():
    model,x=gaussian_example();xyz=np.repeat(x[None],16,axis=0)
    xyz[:,3:,0]+=np.linspace(-.2,1.,16)[:,None]
    frames=np.broadcast_to(np.eye(x.size),(len(xyz),x.size,x.size))
    truth=model.predict_jets(xyz,frames);target=truth.copy();target[-1]+=100.
    weights=np.ones((len(xyz),1));weights[-1]=0.
    model.coefficients[:]=0.
    fitted,report=fit_local_radial_coefficients(model,xyz,frames,target,
        source_roles=['qm_training']*len(xyz),observation_weights=weights)
    assert report['converged'] and fitted.coefficients.shape==(2,4)
    assert abs(fitted.predict_jets(xyz,frames)[:-1]-truth[:-1]).max()<1e-4
    assert report['training_energy_max']>99.


def test_gaussian_local_form_requires_explicit_curve_vdw_references():
    old,_=example()
    with pytest.raises(ValueError,match='explicit qualified vdW'):
        replace(old,radial_form='exp-gaussian-powers',coefficients=np.zeros((2,4)))


def test_distinct_radial_paths_can_share_one_physical_pivot_pair():
    model,x=gaussian_example()
    model=replace(model,pivots=np.array([[0,3],[0,3]]),reference_angstrom=np.array([3.193,3.193]))
    assert len(model._radial_basis.model.exppe_pairs)==1
    assert model.coefficients.shape==(2,4)
    _,g=model.cartesian_energy_gradient(x)
    for i in (0,5,11):
        delta=np.zeros(x.size);delta[i]=1e-5*BOHR_ANGSTROM;delta=delta.reshape(x.shape)
        fd=(model((x+delta)[None])[0]-model((x-delta)[None])[0])/2e-5
        np.testing.assert_allclose(fd,g.ravel()[i],atol=2e-10)
