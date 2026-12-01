import numpy as np
import pytest
from matrix_architect.valence_calibration import invert_two_state_coupling_jet


def test_inverse_coupling_reproduces_lower_adiabat_and_derivatives():
    def e(q):return np.array([1.+.3*q+.2*q*q,1.5-.1*q+.1*q*q,.4+.2*q-.1*q*q])
    first=np.array([[.3],[-.1],[.2]]);second=np.array([[[.4]],[[.2]],[[-.2]]])
    value,g,h=invert_two_state_coupling_jet(e(0.),first,second)
    assert np.linalg.eigvalsh([[1.,value],[value,1.5]])[0]==pytest.approx(.4)
    def coupling(q):
        v=e(q);return np.sqrt((v[0]-v[2])*(v[1]-v[2]))
    step=1e-4
    assert g[0]==pytest.approx((coupling(step)-coupling(-step))/(2*step),abs=1e-9)
    assert h[0,0]==pytest.approx((coupling(step)-2*coupling(0.)+coupling(-step))/step**2,abs=5e-8)


def test_invalid_diabatic_gauge_is_rejected_without_sign_repair():
    with pytest.raises(ValueError,match='both diabatic'):
        invert_two_state_coupling_jet([.2,1.,.4],np.zeros((3,1)),np.zeros((3,1,1)))


def test_high_degree_native_exchange_has_exact_zero_TS_four_jet():
    from matrix_architect.valence_calibration import native_exchange_local_design
    from matrix_architect.asymptotic_pic import AsymptoticPicFactor
    factors=[(AsymptoticPicFactor(0,'native',k),) for k in (3,4,5,6)]
    c,q=native_exchange_local_design(np.ones((1,1)),np.zeros((1,1,1)),factors,[(0,0,0)],[(0,0,0,0)],.25,np.array([.3]))
    np.testing.assert_allclose(c,[[1.5,0.,0.,0.]])
    np.testing.assert_allclose(q,[[7.2,6.,0.,0.]])


def test_formation_aware_native_design_runtime_and_cartesian_derivatives_agree():
    from types import SimpleNamespace
    from matrix_architect import build_native_reference_seed,ValenceConnectivity
    from matrix_architect.native_pic_field import FrozenNativeNonbonded
    from matrix_architect.asymptotic_pic import AsymptoticPicFactor
    from matrix_architect.valence_calibration import NativeValenceAmplitude
    from matrix_chem.primitive_coordinates import Primitive
    from matrix_chem import BOHR_TO_ANGSTROM
    xyz=np.array([[0.,0,0],[1.1,.1,0],[1.8,1.1,.1]])
    primitives=(Primitive('bond',(0,1)),Primitive('bond',(1,2)),Primitive('angle',(0,1,2)))
    prior=SimpleNamespace(d_e_hartree=.2,r0_angstrom=1.1,alpha_per_angstrom=2.,source='test physical prior')
    nb=FrozenNativeNonbonded((1,6,1),((1,2),(2,3)),np.zeros(3),dict(electrostatic=False,uff_vdw=False),'TEST')
    parent=build_native_reference_seed(primitives,xyz,{(0,1):prior,(1,2):prior},nb)
    states=(ValenceConnectivity(3,((0,1),)),ValenceConnectivity(3,((1,2),)))
    factors=[(),(AsymptoticPicFactor(0,'native',3),),tuple(AsymptoticPicFactor(i,'native') for i in range(3))]
    coeff=np.array([.03,-.004,.002])
    model=NativeValenceAmplitude(parent,factors,states,{(0,1):1.2,(1,2):1.2},{(0,1):2.,(1,2):3.},coeff)
    xyz=xyz+np.array([[.02,.01,0],[-.01,0,.01],[0,.03,-.02]])
    p=model(xyz);de,dg,dh=model.design(xyz)
    np.testing.assert_allclose(de@coeff,p.energy_hartree,atol=1e-14)
    np.testing.assert_allclose(dg@coeff,p.gradient_hartree_per_bohr,atol=1e-14)
    np.testing.assert_allclose(dh@coeff,p.hessian_hartree_per_bohr2,atol=1e-14)
    step=1e-5
    for i,e in enumerate(np.eye(9)*step):
        plus,minus=model(xyz+e.reshape(3,3)),model(xyz-e.reshape(3,3))
        assert p.gradient_hartree_per_bohr[i]==pytest.approx((plus.energy_hartree-minus.energy_hartree)/(2*step)*BOHR_TO_ANGSTROM,abs=1e-10)
        np.testing.assert_allclose(p.hessian_hartree_per_bohr2[:,i],(plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*step)*BOHR_TO_ANGSTROM,atol=1e-9)
    assert model.replaced_supports==(0,1)


def test_reaction_adapted_native_correction_cartesian_jets_and_ts_protection():
    from types import SimpleNamespace
    from matrix_chem import BOHR_TO_ANGSTROM
    from matrix_chem.primitive_coordinates import Primitive
    from matrix_architect import build_native_reference_seed, ValenceConnectivity
    from matrix_architect.native_pic_field import FrozenNativeNonbonded
    from matrix_architect.asymptotic_pic import AsymptoticPicFactor
    from matrix_architect.valence_calibration import NativeValenceAmplitude
    from matrix_architect.valence_path_amplitude import NativePathValenceCorrection
    xyz=np.array([[0.,0,0],[1.1,.1,0],[1.8,1.1,.1]])
    primitives=(Primitive('bond',(0,1)),Primitive('bond',(1,2)),Primitive('angle',(0,1,2)))
    prior=SimpleNamespace(d_e_hartree=.2,r0_angstrom=1.1,alpha_per_angstrom=2.,source='test physical prior')
    nb=FrozenNativeNonbonded((1,6,1),((1,2),(2,3)),np.zeros(3),dict(electrostatic=False,uff_vdw=False),'TEST')
    parent=build_native_reference_seed(primitives,xyz,{(0,1):prior,(1,2):prior},nb)
    states=(ValenceConnectivity(3,((0,1),)),ValenceConnectivity(3,((1,2),)))
    base=NativeValenceAmplitude(parent,[(AsymptoticPicFactor(0,'native'),)],states,
        {(0,1):1.2,(1,2):1.2},{(0,1):2.,(1,2):3.})
    s=np.array([-.5,-.2,0.,.1,.3,.5]);u=np.array([s,.2*s*s,.1*s**3]).T
    correction=NativePathValenceCorrection(base,s,u,[1.,0.,0.],width=.5)
    correction.coefficients=np.random.default_rng(19).normal(size=correction.term_count)*.001
    e,g,h=correction.design(xyz)
    np.testing.assert_allclose(e,0.,atol=1e-25)
    np.testing.assert_allclose(g,0.,atol=1e-25)
    np.testing.assert_allclose(h,0.,atol=1e-25)
    displaced=xyz+np.array([[.03,.01,0],[-.01,0,.01],[0,.03,-.02]])
    p=correction(displaced);step=1e-5
    for i,delta in enumerate(np.eye(9)*step):
        plus=correction(displaced+delta.reshape(3,3));minus=correction(displaced-delta.reshape(3,3))
        assert p.gradient_hartree_per_bohr[i]==pytest.approx(
            (plus.energy_hartree-minus.energy_hartree)/(2*step)*BOHR_TO_ANGSTROM,abs=1e-9)
        np.testing.assert_allclose(p.hessian_hartree_per_bohr2[:,i],
            (plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*step)*BOHR_TO_ANGSTROM,atol=1e-7)
    with pytest.raises(ValueError,match='ordered native IRC'):
        NativePathValenceCorrection(base,s,u,[0.,1.,0.],width=.5)


def test_normal_plane_irc_projection_implicit_jets():
    from matrix_architect.valence_path_amplitude import NormalPlaneIRCCoordinate
    s=np.linspace(-1.,1.,9);curve=np.array([s,.2*s*s]).T
    normals=np.array([np.ones_like(s),.4*s]).T
    model=NormalPlaneIRCCoordinate(s,curve,normals)
    u=np.array([.21,.02]);value,g,h=model.coordinate_jet(u);step=1e-5
    for i,e in enumerate(np.eye(2)*step):
        plus,gp,_=model.coordinate_jet(u+e);minus,gm,_=model.coordinate_jet(u-e)
        assert g[i]==pytest.approx((plus-minus)/(2*step),abs=1e-9)
        np.testing.assert_allclose(h[:,i],(gp-gm)/(2*step),atol=1e-8)
    at=.25;n=np.array([1.,.4*at]);transverse=np.array([-n[1],n[0]])
    value,g,h=model.coordinate_jet(np.array([at,.2*at*at]))
    assert value==pytest.approx(at,abs=1e-13)
    assert abs(g@transverse)<1e-12
    with pytest.raises(ValueError,match='orient'):
        NormalPlaneIRCCoordinate(s,curve,-normals)
