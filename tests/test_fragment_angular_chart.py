"""One invariant chart supports molecular shape and physical scalar forces."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from matrix_kinetics.capture_pes import FragmentAngularGramChart,EnvelopedHermiteResidual,BOHR_ANGSTROM


@pytest.mark.parametrize('linear',[False,True])
def test_angular_chart_has_complete_rigid_rank_and_covariant_jets(linear):
    from matrix_smith.fragment_response import relative_rigid_fragment_tangent_frames
    a=np.array([[0.,0.,0.],[.7,.6,0.],[-.7,.6,0.]])
    b=np.array([[3.,.4,.8],[3.4,1.1,.9],[3.5,.2,1.5]])
    if linear:b=b[:2]
    xyz=np.concatenate((a,b));groups=(tuple(range(3)),tuple(range(3,len(xyz))))
    chart=FragmentAngularGramChart(groups);q,jac=chart.jets(xyz[None])
    frames=relative_rigid_fragment_tangent_frames(xyz[None],groups)
    projected=frames[0]@jac[0]
    assert np.linalg.matrix_rank(projected,tol=1.e-9)==(5 if linear else 6)
    rotation=Rotation.from_rotvec([.2,-.4,.3]).as_matrix()
    moved=xyz@rotation.T+[1.,2.,-3.]
    qm,jm=chart.jets(moved[None]);np.testing.assert_allclose(qm,q,atol=1.e-13)
    expected=jac[0].reshape(len(xyz),3,-1).transpose(0,2,1)@rotation.T
    np.testing.assert_allclose(jm[0].reshape(len(xyz),3,-1).transpose(0,2,1),expected,atol=1.e-12)
    # Coincident centroids remain a finite coordinate point.
    overlapping=xyz.copy();overlapping[3:]+=a.mean(0)-b.mean(0)
    assert np.isfinite(chart.jets(overlapping[None])[1]).all()


@pytest.mark.parametrize('radial_parent',[False,True])
def test_radial_angular_field_gradient_and_serialization(radial_parent):
    from matrix_engines.exppe_gaussian import ExpPEGaussianModel
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    xyz=np.array([[0.,0.,0.],[.7,.6,0.],[-.7,.6,0.],[3.,.4,.8],[3.4,1.1,.9]])
    chart=FragmentAngularGramChart(((0,1,2),(3,4)))
    q=chart.features(xyz[None]);dimension=q.shape[1]
    residual=EnvelopedHermiteResidual(q,np.eye(dimension)[None],
        np.random.default_rng(42).normal(size=1+dimension)*.01,np.ones(dimension),.5,1.,
        reflection=(1.,)*dimension,envelope_indices=(0,),envelope_feature_power=-4)
    pair=ExpPEGaussianModel(('H',)*5,np.array([0,0,0,1,1]),np.zeros(5),np.full(5,.3),
        np.array([[0,3,0]]),np.array([.001]),np.array([3.]),np.array([12.]),hardness_hartree=np.ones(5))
    if radial_parent:
        from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
        zero=EnvelopedHermiteResidual(q,np.eye(dimension)[None],np.zeros(1+dimension),
            np.ones(dimension),.5,1.,reflection=(1.,)*dimension,
            envelope_indices=(0,),envelope_feature_power=-4)
        pair=ScanCompletedPairInteraction(PairResidualInteraction(pair,chart,zero),())
    field=PairResidualInteraction(pair,chart,residual);e,g=field.cartesian_energy_gradient(xyz)
    direction=np.random.default_rng(19).normal(size=xyz.shape);direction/=np.linalg.norm(direction)
    h=1.e-5
    fd=(field((xyz+h*direction)[None])[0]-field((xyz-h*direction)[None])[0])/(2*h)*BOHR_ANGSTROM
    assert abs(fd-np.sum(g*direction))<1.e-9
    replay=PairResidualInteraction.from_dict(field.to_dict())
    assert replay.potential_id==field.potential_id
    np.testing.assert_allclose(replay(xyz[None]),[e],atol=1.e-14)
    frames=np.random.default_rng(814).normal(size=(1,5,xyz.size))
    prediction=field.predict_jets(xyz[None],frames)
    np.testing.assert_allclose(prediction[0,0],e,atol=1.e-14)
    np.testing.assert_allclose(prediction[0,1:],frames[0]@g.ravel(),atol=1.e-13)
