"""Planar off-atom sites preserve scalar forces, covariance and serialization."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from matrix_engines.exppe_gaussian import ExpPEGaussianModel,BOHR_ANGSTROM
from matrix_engines.mapped_exppe_gaussian import MappedExpPEGaussianModel
from matrix_engines.virtual_sites import mapped_sites


def model_and_geometry():
    xyz=np.array([[0.,0.,0.],[.76,.58,0.],[-.76,.58,0.],
                  [3.1,.2,.4],[3.86,.78,.4],[2.34,.78,.4]])
    recipes=[]
    for o in (0,3):
        for sign in (-1.,1.):
            recipes.append(dict(kind='frame',origin=o,axis=o+1,plane=o+2,
                                components=[0.,0.,sign],distance_angstrom=.25))
    base=ExpPEGaussianModel(atoms=('O','H','H')*2+('O',)*4,
        fragment_ids=np.array([0,0,0,1,1,1,0,0,1,1]),
        charges_e=np.array([.2,.1,.1,.2,.1,.1,-.2,-.2,-.2,-.2]),
        gaussian_sigma_angstrom=np.full(10,.3),exppe_pairs=np.array([[0,3,0]]),
        epsilon_hartree=np.array([.001]),r_min_angstrom=np.array([3.]),
        alpha=np.array([12.]),hardness_hartree=np.ones(10))
    return MappedExpPEGaussianModel(('O','H','H')*2,tuple(recipes),base),xyz


def test_off_plane_sites_have_correct_forces_and_fragment_charges():
    field,xyz=model_and_geometry();sites=mapped_sites(xyz[None],field.recipes)[0]
    assert abs(sites[6,2])==.25
    e,g,q,_=field.evaluate_arrays(xyz[None]);step=2.e-5
    for a,c in ((0,0),(1,2),(4,1)):
        plus,minus=xyz.copy(),xyz.copy();plus[a,c]+=step;minus[a,c]-=step
        derivative=(field(plus[None])[0]-field(minus[None])[0])/(2*step)*BOHR_ANGSTROM
        assert abs(derivative-g[0,a,c])<1.e-8
    for f in (0,1):assert abs(q[0,field.model.fragment_ids==f].sum())<1.e-12


def test_mapped_field_is_covariant_and_roundtrips():
    field,xyz=model_and_geometry();rotation=Rotation.from_rotvec([.2,-.3,.4]).as_matrix()
    e,g=field.cartesian_energy_gradient(xyz)
    moved=xyz@rotation.T+[1.,-2.,3.];em,gm=field.cartesian_energy_gradient(moved)
    assert abs(e-em)<1.e-12
    np.testing.assert_allclose(gm,g@rotation.T,atol=1.e-11)
    restored=MappedExpPEGaussianModel.from_dict(field.to_dict())
    assert restored.potential_id==field.potential_id
    np.testing.assert_allclose(restored(xyz[None]),[e],atol=1.e-14)


@pytest.mark.parametrize('inverse',[False,True])
def test_mapped_pair_and_conservative_residual_share_cartesian_forces(inverse):
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import PairDistanceChart,EnvelopedHermiteResidual
    pair,xyz=model_and_geometry()
    chart=PairDistanceChart(((0,3),(1,4),(2,5)),inverse=inverse)
    points=chart.features(xyz[None])
    residual=EnvelopedHermiteResidual(points,np.eye(3)[None],np.array([.01,.02,-.01,.03]),
        np.ones(3),.5,1.,reflection=(1.,1.,1.),envelope_feature_power=-1 if inverse else 1)
    field=PairResidualInteraction(pair,chart,residual)
    e,g=field.cartesian_energy_gradient(xyz)
    direction=np.random.default_rng(42).normal(size=xyz.shape);direction/=np.linalg.norm(direction)
    step=1.e-5
    derivative=(field((xyz+step*direction)[None])[0]-field((xyz-step*direction)[None])[0])/(2*step)*BOHR_ANGSTROM
    assert abs(derivative-np.sum(direction*g))<1.e-8
    replay=PairResidualInteraction.from_dict(field.to_dict())
    assert replay.potential_id==field.potential_id
    np.testing.assert_allclose(replay(xyz[None]),[e],atol=1.e-14)
    far=xyz.copy();far[3:]+=np.array([100.,0.,0.])
    assert abs(residual.energy_values(chart.features(far[None]))[0])<1.e-12


def test_radial_baseline_can_precede_intermediate_residual_and_roundtrip():
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import PairDistanceChart,EnvelopedHermiteResidual
    from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
    pair,xyz=model_and_geometry();chart=PairDistanceChart(((0,3),(1,4),(2,5)))
    q=chart.features(xyz[None]);directions=np.eye(3)[None]
    def residual(coeff):return EnvelopedHermiteResidual(q,directions,np.array(coeff),np.ones(3),.5,1.,reflection=(1.,)*3)
    parent=PairResidualInteraction(pair,chart,residual([0.,0.,0.,0.]))
    radial=ScanCompletedPairInteraction(parent,())
    field=PairResidualInteraction(radial,chart,residual([.01,.02,-.01,.03]))
    replay=PairResidualInteraction.from_dict(field.to_dict())
    assert replay.potential_id==field.potential_id
    frames=np.random.default_rng(814).normal(size=(1,5,xyz.size))
    e,g=field.cartesian_energy_gradient(xyz)
    prediction=field.predict_jets(xyz[None],frames)
    np.testing.assert_allclose(prediction[0,0],e,atol=1.e-14)
    np.testing.assert_allclose(prediction[0,1:],frames[0]@g.ravel(),atol=1.e-14)
    np.testing.assert_array_equal(replay.predict_jets(xyz[None],frames),prediction)
    direction=frames[0,0].reshape(xyz.shape);direction/=np.linalg.norm(direction)
    h=1.e-5
    fd=(field((xyz+h*direction)[None])[0]-field((xyz-h*direction)[None])[0])/(2*h)*BOHR_ANGSTROM
    np.testing.assert_allclose(fd,np.sum(g*direction),atol=1.e-8,rtol=0)
