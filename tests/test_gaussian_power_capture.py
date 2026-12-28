import numpy as np
import pytest
from matrix_engines.capture_radial_forms import gaussian_power_exp_features
from matrix_engines.exppe_gaussian import ExpPEGaussianModel,BOHR_ANGSTROM
from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel


def model():
    return ExpPEGaussianModel(('O','H','N','H'),[0,0,1,1],[-.2,.2,-.3,.3],[.4]*4,
        [[0,2,0],[0,3,1],[1,2,1],[1,3,2]],[.003,.002,.001],[3.]*3,[9.]*3,
        radial_form='exp-gaussian-powers',attraction4_hartree=[.001]*3,
        attraction6_hartree=[.0003]*3,attraction8_hartree=[.0001]*3,
        gaussian_attraction_beta_per_angstrom=.5)


def test_origin_tail_and_derivatives():
    r=np.array([0.,1e-12,1e-5,.3,1.3,3.,8.,30.])
    v,d=gaussian_power_exp_features(r,3.,3.)
    np.testing.assert_allclose(v[0,1:],-np.array([(3/np.sqrt(np.pi))**n for n in (4,6,8)]),rtol=1e-14)
    np.testing.assert_array_equal(d[0,1:],0.)
    for i,n in enumerate((4,6,8),1):assert v[-1,i]==pytest.approx(-(3/r[-1])**n,rel=1e-14)
    rr=r[3:];h=1e-6
    finite=(gaussian_power_exp_features(rr+h,3.,3.)[0]-gaussian_power_exp_features(rr-h,3.,3.)[0])/(2*h)
    np.testing.assert_allclose(finite,d[3:],rtol=1e-7,atol=1e-8)
    assert np.all(d[1:,1:]>0)


def test_cartesian_force_charge_constancy_and_replay():
    m=model();x=np.array([[[0.,0,0],[.9,0,0],[3.,.5,.4],[3.4,1.1,.2]],
                         [[0.,0,0],[.9,0,0],[4.,.1,.3],[4.5,.7,.1]]])
    e,g,q,details=m.evaluate_arrays(x)
    np.testing.assert_array_equal(q,np.broadcast_to(m.charges_e,q.shape))
    np.testing.assert_array_equal(details['polarization'],0.)
    for i in range(12):
        delta=np.zeros_like(x);delta.reshape(2,-1)[:,i]=1e-5*BOHR_ANGSTROM
        finite=(m(x+delta)-m(x-delta))/(2e-5)
        np.testing.assert_allclose(finite,g.reshape(2,-1)[:,i],atol=1e-9,rtol=1e-6)
    replay=ExpPEGaussianModel.from_dict(m.to_dict())
    assert replay.potential_id==m.potential_id
    np.testing.assert_array_equal(replay(x),e)
    np.testing.assert_allclose(g.sum(1),0.,atol=1e-14)
    np.testing.assert_allclose(np.cross(x,g).sum(1),0.,atol=1e-13)
    np.testing.assert_allclose(m(-x),e,atol=1e-14)


def test_charge_response_forbidden():
    r=model().to_dict();r['hardness_hartree']=[.3]*4
    with pytest.raises(ValueError,match='fixed charges'):ExpPEGaussianModel.from_dict(r)


def test_joint_fit_design_and_role_isolation():
    from matrix_kinetics.capture_radial_linear import fit_gaussian_power_pair,pair_radial_design
    m=model();mapped=MappedExpPEGaussianModel(m.atoms,(),m)
    rng=np.random.default_rng(42);x=np.repeat(np.array([[[0.,0,0],[.9,0,0],[3.,.5,.4],[3.4,1.1,.2]]]),18,axis=0)
    x[:,2:]+=rng.uniform(-.3,1.,(18,1,3));f=rng.normal(size=(18,3,12))
    e,g,_,_=mapped.evaluate_arrays(x);y=np.column_stack((e,np.einsum('nka,na->nk',f,g.reshape(18,-1))))
    fitted,report=fit_gaussian_power_pair(mapped,x,f,y,source_roles=['qm_training']*18,reference=m.r_min_angstrom)
    assert report['optimizer_converged']
    assert report['training_energy_max']<1e-7 and report['training_gradient_max']<1e-7
    with pytest.raises(ValueError,match='construction'):
        fit_gaussian_power_pair(mapped,x,f,y,source_roles=['qm_validation']*18)
    a=pair_radial_design(mapped,x,f,3.,reference=m.r_min_angstrom,form='exp-gaussian-powers')
    r=m.to_dict();r['charges_e']=[0.]*4;zero_charge=ExpPEGaussianModel.from_dict(r)
    radial_e,radial_g,_,_=zero_charge.evaluate_arrays(x)
    coefficient=np.stack((m.epsilon_hartree,m.attraction4_hartree,m.attraction6_hartree,m.attraction8_hartree),axis=1).ravel()
    expected=np.column_stack((radial_e,np.einsum('nka,na->nk',f,radial_g.reshape(18,-1))))
    np.testing.assert_allclose(a@coefficient,expected,atol=1e-14)


def test_repulsive_wall_and_vdw_reference_owner():
    from matrix_architect.capture_pair_seed import scaled_vdw_pair_references
    from matrix_oracle.auxiliary_contacts import qualified_vdw_radius
    radii,proof=scaled_vdw_pair_references(('O','H','N'),((0,2),(1,2)))
    assert radii[0]==pytest.approx(.85*(qualified_vdw_radius(8)[0]+qualified_vdw_radius(7)[0]))
    assert all(p['sources'] for p in proof)
    r=np.linspace(.1,1.3,129)
    value,derivative=gaussian_power_exp_features(r,3.,radii[0])
    coefficients=np.array([.003,.001,.0003,.0001])
    assert np.all(value@coefficients>0)
    assert np.all(derivative@coefficients<0)


def test_gaussian_power_design_has_no_implicit_three_angstrom_reference():
    from matrix_kinetics.capture_radial_linear import pair_radial_design
    m=model();mapped=MappedExpPEGaussianModel(m.atoms,(),m)
    with pytest.raises(ValueError,match='explicit qualified vdW'):
        pair_radial_design(mapped,np.zeros((1,4,3)),np.zeros((1,1,12)),3.,form='exp-gaussian-powers')


def test_repulsive_shift_k_does_not_change_gaussian_power_columns():
    r=np.array([.1,1.,2.,4.,8.]);r0=3.2;b=3.;k=.85
    v,d=gaussian_power_exp_features(r,b,r0)
    vk,dk=gaussian_power_exp_features(r,b,r0,repulsion_scale=k)
    np.testing.assert_array_equal(v[:,1:],vk[:,1:])
    np.testing.assert_array_equal(d[:,1:],dk[:,1:])
    np.testing.assert_allclose(vk[:,0]/v[:,0],np.exp(b*(k-1)*r0),rtol=1e-14)
    # K is redundant with a freely fitted amplitude, at fixed b.
    np.testing.assert_allclose(vk[:,0]*np.exp(b*(1-k)*r0),v[:,0],rtol=1e-14)
