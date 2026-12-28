"""Conservation, reference transport and ZAFF-independent fit checks."""
import numpy as np
import pytest
from matrix_kinetics.capture_pes import HermitePatch,LocalHermiteSurface,RigidPoseChart,IntramolecularFF,BOHR_ANGSTROM
from matrix_kinetics.capture_nn import EnergyGradientNetwork


def data():
    rng=np.random.default_rng(42);x=rng.uniform(-1,1,(18,2));dx=np.broadcast_to(np.eye(2),(len(x),2,2)).copy()
    e=.003*np.sin(x[:,0])+.001*x[:,1]**2
    g=np.column_stack((.003*np.cos(x[:,0]),.002*x[:,1]))
    return x,e,g,dx


def test_hermite_interpolates_energies_and_forces_and_is_conservative():
    x,e,g,dx=data();model=HermitePatch.fit(x,e,g,dx,lengths=[1.,1.],regularization=1e-12)
    ee,gg=model.predict(x)
    np.testing.assert_allclose(ee,e,atol=2e-8,rtol=0);np.testing.assert_allclose(gg,g,atol=2e-8,rtol=0)
    test=np.array([[.15,-.2],[.4,.6]])
    _,grad=model.predict(test)
    for i in range(2):
        step=np.eye(2)[i]*1e-3
        finite=(model.predict(test+step)[0]-model.predict(test-step)[0])/(2e-3)
        np.testing.assert_allclose(finite,grad[:,i],atol=1e-9,rtol=0)


def test_transported_reference_is_preserved_in_value_and_radial_derivative():
    x,_,_,dx=data();ref=x.copy();ref[:,1]=0
    dr=np.broadcast_to(np.diag([1.,0.]),dx.shape)
    e=.003*np.sin(x[:,0])*x[:,1]+.001*x[:,1]**2
    g=np.column_stack((.003*np.cos(x[:,0])*x[:,1],.003*np.sin(x[:,0])+.002*x[:,1]))
    model=HermitePatch.fit(x,e,g,dx,lengths=[1.,1.],anchors=ref,anchor_directions=dr,regularization=1e-10)
    query=np.column_stack((np.linspace(-.9,.9,9),np.zeros(9)))
    ee,gg=model.predict(query,anchors=query,anchor_directions=np.broadcast_to(np.diag([1.,0.]),(9,2,2)))
    np.testing.assert_allclose(ee,0.,atol=2e-14);np.testing.assert_allclose(gg[:,0],0.,atol=2e-14)


def test_partition_gradient_includes_weight_derivatives():
    x,e,g,dx=data();left=HermitePatch.fit(x[:12],e[:12],g[:12],dx[:12],lengths=1.)
    right=HermitePatch.fit(x[6:],1.1*e[6:],1.1*g[6:],dx[6:],lengths=.8)
    model=LocalHermiteSurface((left,right),np.array([[-.4,0],[.4,0]]),np.array([.7,.7]))
    q=np.array([[.1,.2],[.6,-.5]]);_,grad=model.predict(q)
    for i in range(2):
        delta=np.eye(2)[i]*1e-5
        finite=(model.predict(q+delta)[0]-model.predict(q-delta)[0])/(2e-5)
        np.testing.assert_allclose(finite,grad[:,i],atol=2e-9,rtol=0)
    replay=LocalHermiteSurface.from_dict(model.to_dict())
    np.testing.assert_allclose(replay.predict(q)[0],model.predict(q)[0],atol=1e-14)


def test_pose_chart_is_rigid_motion_invariant_and_has_correct_jacobian():
    chart=RigidPoseChart((0,1,2),(3,4))
    x=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[2.,1.,3.],[2.5,1.5,3.2]]])
    q,jac=chart.jets(x)
    from scipy.spatial.transform import Rotation
    rotation=Rotation.from_rotvec([.2,-.4,.3]).as_matrix()
    np.testing.assert_allclose(chart.features(x@rotation.T+np.array([3.,1.,-2.])),q,atol=1e-14)
    for i in (0,5,11):
        delta=np.zeros_like(x);delta.reshape(1,-1)[:,i]=1e-5*BOHR_ANGSTROM
        finite=(chart.features(x+delta)-chart.features(x-delta))/(2e-5)
        np.testing.assert_allclose(finite,jac[:,i],atol=2e-9,rtol=0)


def test_neural_export_has_conservative_gradient_without_torch_runtime():
    rng=np.random.default_rng(14)
    model=EnergyGradientNetwork(((rng.normal(size=(6,2)),rng.normal(size=6)),(rng.normal(size=(1,6)),np.zeros(1))),np.zeros(2),np.ones(2),.005,dict(test=True))
    q=np.array([[.3,-.4]]);e,g=model.predict(q)
    replay=EnergyGradientNetwork.from_dict(model.to_dict())
    for i in range(2):
        delta=np.eye(2)[i]*1e-5
        finite=(replay.predict(q+delta)[0]-replay.predict(q-delta)[0])/(2e-5)
        np.testing.assert_allclose(finite,g[:,i],atol=1e-10,rtol=0)


def test_neural_training_refuses_validation_data():
    pytest.importorskip('torch')
    x,e,g,dx=data()
    with pytest.raises(ValueError,match='provenance'):
        EnergyGradientNetwork.fit(x,e,g,dx,source_kinds=['qm_validation']*len(x),source_ids=[str(i) for i in range(len(x))],epochs=1)


def test_neural_training_uses_energy_and_gradient_labels():
    torch=pytest.importorskip('torch');torch.set_num_threads(1)
    x,e,g,dx=data()
    model=EnergyGradientNetwork.fit(x,e,g,dx,source_kinds=['qm_training']*len(x),source_ids=[str(i) for i in range(len(x))],hidden=(16,16),epochs=1000,seed=8)
    ee,gg=model.predict(x)
    assert np.max(abs(ee-e))<2e-4 and np.max(abs(gg-g))<2e-4
    assert model.provenance['energy_and_gradient_loss']


def test_matern_hermite_gradient_matches_independent_difference():
    x,e,g,dx=data();model=HermitePatch.fit(x,e,g,dx,lengths=.8,kernel_kind='matern52',regularization=1e-11)
    q=np.array([[.15,-.2],[.4,.6]]);_,gradient=model.predict(q)
    for i in range(2):
        delta=np.eye(2)[i]*1e-4
        finite=(model.predict(q+delta)[0]-model.predict(q-delta)[0])/(2e-4)
        np.testing.assert_allclose(finite,gradient[:,i],atol=2e-9,rtol=0)


def test_pair_features_and_physical_mean_are_conservative():
    from matrix_kinetics.capture_pes import PairDistanceChart,PairDipoleMean
    xyz=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[2.,1.,3.],[2.5,1.5,3.2]]])
    pairs=tuple((a,b) for a in range(3) for b in (3,4))
    for inverse in (False,True):
        chart=PairDistanceChart(pairs,inverse);value,jac=chart.jets(xyz)
        d=np.zeros_like(xyz);d[0,3,1]=1e-5*BOHR_ANGSTROM
        finite=(chart.features(xyz+d)-chart.features(xyz-d))/(2e-5)
        np.testing.assert_allclose(finite,jac[:,10],atol=1e-9,rtol=0)
    mean=PairDipoleMean(pairs,tuple(range(6)),RigidPoseChart((0,1,2),(3,4)),np.r_[np.full(6,-1e-4),np.full(6,1e-5),[2e-4,-3e-4]])
    _,g=mean.cartesian_energy_gradient(xyz[0])
    for i in (0,5,10,14):
        delta=np.zeros_like(xyz);delta.reshape(1,-1)[:,i]=1e-5*BOHR_ANGSTROM
        finite=(mean(xyz+delta)-mean(xyz-delta))/(2e-5)
        np.testing.assert_allclose(finite,g.ravel()[i],atol=1e-10,rtol=0)


def test_generic_intramolecular_ff_adds_deformation_once():
    class ZeroInteraction:
        def cartesian_energy_gradient(self,x):return 0.,np.zeros_like(x)
    class BondFF:
        def cartesian_energy_gradient(self,x):
            v=x[1]-x[0];r=np.linalg.norm(v);d=.1*(r-1.);g=d*v/r*BOHR_ANGSTROM
            return .05*(r-1.)**2,np.array([-g,g])
    reference=np.array([[0.,0.,0.],[1.,0.,0.]])
    model=IntramolecularFF.bind(ZeroInteraction(),((0,1),(2,3)),(BondFF(),BondFF()),(reference,reference),('optimized-bond-A-v1','optimized-bond-B-v1'))
    xyz=np.array([[0.,0.,0.],[1.1,0.,0.],[4.,0.,0.],[5.2,0.,0.]])
    e,g=model.cartesian_energy_gradient(xyz)
    assert e==pytest.approx(.05*(.1**2+.2**2),abs=1e-14)
    np.testing.assert_allclose(g.sum(0),0.,atol=1e-15)


def test_compact_partition_rejects_extrapolation_and_has_conservative_gradient():
    x,e,g,dx=data()
    patch=HermitePatch.fit(x,e,g,dx,lengths=.8,kernel_kind='matern52')
    shifted=HermitePatch.fit(x,e+.001,g,dx,lengths=.8,kernel_kind='matern52')
    model=LocalHermiteSurface((patch,shifted),np.array([[-.4,0],[.4,0]]),np.ones(2),'compact_c2')
    q=np.array([[.1,.2],[.6,-.5]])
    weight,dw=model.partition(q,np.broadcast_to(np.eye(2),(2,2,2)))
    np.testing.assert_allclose(weight.sum(1),1.,atol=1e-14)
    np.testing.assert_allclose(dw.sum(1),0.,atol=1e-14)
    _,gradient=model.predict(q)
    for i in range(2):
        delta=np.eye(2)[i]*1e-4
        finite=(model.predict(q+delta)[0]-model.predict(q-delta)[0])/(2e-4)
        np.testing.assert_allclose(finite,gradient[:,i],atol=2e-9,rtol=0)
    replay=LocalHermiteSurface.from_dict(model.to_dict())
    np.testing.assert_allclose(replay.predict(q)[0],model.predict(q)[0],atol=1e-14)
    with pytest.raises(ValueError,match='coverage'):
        replay.predict(np.array([[3.,0.]]))


def test_matern32_energy_gradient_covariance_is_conservative():
    x,e,g,dx=data();model=HermitePatch.fit(x,e,g,dx,lengths=.8,kernel_kind='matern32',regularization=1e-11)
    q=np.array([[.15,-.2],[.4,.6]]);_,gradient=model.predict(q)
    for i in range(2):
        delta=np.eye(2)[i]*1e-5
        finite=(model.predict(q+delta)[0]-model.predict(q-delta)[0])/(2e-5)
        np.testing.assert_allclose(finite,gradient[:,i],atol=2e-9,rtol=0)


def test_symmetric_envelope_derivative_and_serialization():
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    rng=np.random.default_rng(59);q=rng.normal(size=(8,6));D=np.broadcast_to(np.eye(6),(8,6,6))
    f=EnvelopedHermiteResidual(q,D,rng.normal(size=56)*.01,np.ones(6),.4,1.)
    test=rng.normal(size=(2,6));e,g=f.predict(test)
    for i in range(6):
        delta=np.eye(6)[i]*1e-5
        finite=(f.energy_values(test+delta)-f.energy_values(test-delta))/(2e-5)
        np.testing.assert_allclose(finite,g[:,i],atol=1e-11,rtol=1e-7)
    signs=np.array(f.reflection);ee,gg=f.predict(test*signs)
    np.testing.assert_allclose(ee,e,atol=1e-16)
    np.testing.assert_allclose(gg,g*signs,atol=1e-16)
    replay=EnvelopedHermiteResidual.from_dict(f.to_dict())
    np.testing.assert_allclose(replay.energy_values(test),e,atol=1e-16)


@pytest.mark.parametrize("chart_kind", ["two-nucleus", "position-axis", "pair-distances"])
def test_pair_residual_cartesian_pullback(chart_kind):
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual,RigidNuclearChart,PairDistanceChart
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_engines.exppe_gaussian import ExpPEGaussianModel
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[2.,1.,3.],[2.5,1.5,3.2]])
    chart_type = RigidNuclearChart if chart_kind == 'two-nucleus' else RigidPoseChart
    chart = (PairDistanceChart(((3,0),(3,1),(3,2),(4,0),(4,1),(4,2)))
             if chart_kind == 'pair-distances' else chart_type((0,1,2),(3,4)))
    rng=np.random.default_rng(18)
    centres=chart.features(xyz[None])+rng.normal(size=(8,6))*.3
    residual=EnvelopedHermiteResidual(centres,np.broadcast_to(np.eye(6),(8,6,6)),rng.normal(size=56)*.01,np.ones(6),.4,1.)
    pair=ExpPEGaussianModel(('C','H','H','O','H'),[0,0,0,1,1],[.1,.05,-.15,-.3,.3],[.4]*5,
        [[0,3,0]],[.0003],[3.],[12.],hardness_hartree=[.3]*5)
    field=PairResidualInteraction(pair,chart,residual);e,g=field.cartesian_energy_gradient(xyz)
    for i in range(xyz.size):
        delta=np.zeros_like(xyz);delta.flat[i]=1e-5*BOHR_ANGSTROM
        finite=(field((xyz+delta)[None])[0]-field((xyz-delta)[None])[0])/(2e-5)
        np.testing.assert_allclose(finite,g.flat[i],atol=1e-10,rtol=1e-7)
    replay=PairResidualInteraction.from_dict(field.to_dict())
    assert replay.potential_id==field.potential_id
    np.testing.assert_allclose(g.sum(0),0.,atol=1e-14)
    np.testing.assert_allclose(np.cross(xyz,g).sum(0),0.,atol=1e-14)


def test_generic_distance_residual_permutation_symmetry_and_forces():
    from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
    rng = np.random.default_rng(128)
    points = rng.uniform(.5, 3., (5, 4))
    directions = np.broadcast_to(np.eye(4), (5, 4, 4))
    permutation = (1, 0, 3, 2)
    field = EnvelopedHermiteResidual(points, directions, rng.normal(size=25)*.03,
        np.array([.7, .7, 1.1, 1.1]), .4, 1., reflection=(1.,)*4,
        envelope_indices=(0, 1, 2, 3), symmetry_permutations=((0, 1, 2, 3), permutation))
    q = rng.uniform(.5, 3., (2, 4))
    e, g = field.predict(q)
    ee, gg = field.predict(q[:, permutation])
    np.testing.assert_allclose(ee, e, atol=1e-16)
    np.testing.assert_allclose(gg, g[:, permutation], atol=1e-16)
    for i in range(4):
        step = np.eye(4)[i]*1e-5
        finite = (field.energy_values(q+step)-field.energy_values(q-step))/(2e-5)
        np.testing.assert_allclose(finite, g[:, i], atol=2e-12, rtol=2e-7)
    replay = EnvelopedHermiteResidual.from_dict(field.to_dict())
    np.testing.assert_allclose(replay.energy_values(q), e, atol=1e-16)
    record = field.to_dict(); record['lengths'][0] = 2.
    with pytest.raises(ValueError, match='preserve feature symmetry'):
        EnvelopedHermiteResidual.from_dict(record)
