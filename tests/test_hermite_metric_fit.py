"""Independent parity and complete-block deletion checks for metric fitting."""
import numpy as np
import pytest
torch = pytest.importorskip('torch')
from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
from matrix_kinetics.hermite_metric_fit import (
    covariance_torch, configuration_deletion_torch, symmetry_metric_groups)


def fixture():
    rng = np.random.default_rng(814)
    q = 2+rng.random((5, 3))
    dq = rng.normal(size=(5, 2, 3))
    return EnvelopedHermiteResidual(q, dq, np.zeros(15), np.array([.7, .7, 1.2]),
        .4, 1., reflection=(1.,)*3, symmetry_permutations=((0, 1, 2), (1, 0, 2)))


def test_metric_covariance_and_parameter_derivatives_match_scalar_owner():
    model = fixture()
    p = torch.tensor(np.r_[np.log(model.lengths), .4], requires_grad=True)
    matrix = covariance_torch(model, p[:3], p[3])
    np.testing.assert_allclose(matrix.detach(), model.covariance(model.points, model.directions),
                               rtol=2.e-13, atol=1.e-16)
    rng = np.random.default_rng(19)
    weights = rng.normal(size=matrix.shape)
    (matrix*torch.tensor(weights)).sum().backward()
    direction = np.array([.3, .3, -.2, .1])
    def scalar(step):
        v = p.detach().numpy()+step*direction
        model.lengths = np.exp(v[:3]); model.mixture = v[3]
        return np.sum(weights*model.covariance(model.points, model.directions))
    fd = (scalar(1.e-5)-scalar(-1.e-5))/2.e-5
    assert abs(fd-float(p.grad@torch.tensor(direction))) < 1.e-10


def test_complete_configuration_deletion_matches_independent_refits():
    model = fixture()
    matrix = covariance_torch(model, torch.tensor(np.log(model.lengths)), .4)
    targets = np.random.default_rng(55).normal(size=(15, 2))*.001
    noise = .03
    errors, coefficients, training_error = configuration_deletion_torch(
        matrix, torch.tensor(targets), 3, torch.tensor(np.log(noise)))
    k = matrix.detach().numpy(); scale = np.sqrt(np.diag(k))
    penalized = k+(noise**2+1.e-12)*np.diag(scale**2)
    for i in range(5):
        omitted = np.arange(3*i, 3*i+3)
        kept = np.setdiff1d(np.arange(15), omitted)
        predict = k[np.ix_(omitted, kept)]@np.linalg.solve(penalized[np.ix_(kept, kept)], targets[kept])
        np.testing.assert_allclose(errors.detach()[i], targets[omitted]-predict, rtol=2.e-10, atol=1.e-14)
    np.testing.assert_allclose(training_error.detach().reshape(15, 2),
                               targets-k@coefficients.detach().numpy(), atol=1.e-14)


def test_metric_groups_and_exact_symmetry():
    np.testing.assert_array_equal(symmetry_metric_groups(((0, 1, 2), (1, 0, 2))), [0, 0, 1])
    with pytest.raises(ValueError):
        symmetry_metric_groups(((0, 1, 2), (1, 2, 0)))


def test_automatic_body_chart_covariance_symmetry_and_force_pullback():
    from scipy.spatial.transform import Rotation
    from matrix_kinetics.capture_pes import FragmentBodyChart, BOHR_ANGSTROM
    # Nonlinear target with an exact exchange and a diatomic rotor, all anonymous.
    x=np.array([[0.,0.,0.],[.8,1.,0.],[.8,-1.,0.],[3.,.4,.7],[3.3,1.1,.9]])
    chart=FragmentBodyChart.from_reference(x,((0,1,2),(3,4)))
    matrices=chart.symmetry_matrices(x,((0,1,2,3,4,5),(0,1,4,5,2,3)))
    assert len(matrices)==4
    batch=np.array([x,x+np.random.default_rng(42).normal(size=x.shape)*.01])
    q,jac=chart.jets(batch)
    frames=np.random.default_rng(22).normal(size=(2,2,15))
    dq=np.einsum('nka,nap->nkp',frames,jac)
    model=EnvelopedHermiteResidual(q,dq,np.arange(6)*.001,
        np.r_[np.full(3,.8),np.full(6,.4)],.3,1.,reflection=(1.,)*9,
        symmetry_matrices=matrices)
    e,g=model.predict(q)
    for m in matrices:
        np.testing.assert_allclose(model.energy_values(q@m),e,atol=1.e-14)
    swapped=x[[0,2,1,3,4]]
    np.testing.assert_allclose(model.energy_values(chart.features(swapped[None])),e[:1],atol=1.e-14)
    rotated=x@Rotation.from_rotvec([.2,.3,-.4]).as_matrix()+[2.,-3.,1.]
    np.testing.assert_allclose(chart.features(rotated[None]),q[:1],atol=1.e-14)
    direction=np.random.default_rng(31).normal(size=x.shape);step=1.e-5
    fd=(model.energy_values(chart.features((x+step*direction)[None]))-
        model.energy_values(chart.features((x-step*direction)[None])))*BOHR_ANGSTROM/(2*step)
    assert abs(fd[0]-np.sum((jac[0]@g[0]).reshape(x.shape)*direction))<1.e-10
    replay=EnvelopedHermiteResidual.from_dict(model.to_dict())
    np.testing.assert_allclose(replay.energy_values(q),e,atol=1.e-15)
    np.testing.assert_allclose(covariance_torch(model,torch.tensor(np.log(model.lengths)),.3).detach(),
        model.covariance(q,dq),rtol=1.e-12,atol=1.e-15)


def test_body_chart_field_json_accepts_numpy_fragment_indices():
    import json
    from matrix_kinetics.capture_pair_field import PairResidualInteraction
    from matrix_kinetics.capture_pes import FragmentBodyChart
    class Pair:
        def to_dict(self):return {}
    x=np.array([[0.,0.,0.],[1.,1.,0.],[1.,-1.,0.],[3.,0.,0.],[3.5,.4,0.]])
    chart=FragmentBodyChart.from_reference(x,(np.arange(3),np.arange(3,5)))
    q=chart.features(x[None]);dq=np.zeros((1,1,9))
    residual=EnvelopedHermiteResidual(q,dq,np.zeros(2),np.ones(9),.5,1.,reflection=(1.,)*9)
    record=PairResidualInteraction(Pair(),chart,residual).to_dict()
    assert json.loads(json.dumps(record))['chart']['frame_atoms']==list(map(int,chart.frame_atoms))


@pytest.mark.parametrize('power',[-4,-1,1])
def test_distance_power_pullback_and_physical_envelope(power):
    from matrix_kinetics.capture_pes import PairDistanceChart,BOHR_ANGSTROM
    x=np.array([[[0.,0.,0.],[.6,1.,0.],[3.,.4,.7],[3.3,1.1,.9]]])
    chart=PairDistanceChart(((0,2),(0,3),(1,2),(1,3)),power=power)
    q,jac=chart.jets(x);direction=np.random.default_rng(814).normal(size=x.shape)
    step=1.e-5
    fd=(chart.features(x+step*direction)-chart.features(x-step*direction))*BOHR_ANGSTROM/(2*step)
    np.testing.assert_allclose(fd,np.einsum('na,nap->np',direction.reshape(1,-1),jac),atol=2.e-10)
    model=EnvelopedHermiteResidual(q,np.zeros((1,1,4)),np.zeros(2),np.ones(4),.5,1.,
        reflection=(1.,)*4,envelope_indices=tuple(range(4)),envelope_feature_power=power)
    r=PairDistanceChart(chart.pairs).features(x)
    np.testing.assert_allclose(model.envelope_operator(q,np.zeros((1,1,4)))[:,0,0],
                               (1+np.sum(r*r,axis=1)/9.)**-4,atol=1.e-16)
