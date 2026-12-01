import numpy as np
from numpy.testing import assert_allclose

from matrix_architect.partitioned_residual import (
    PartitionedResidualFit, ResidualJets, contact_weight_jets, residual_covariance,
)


def jets(x):
    x = np.atleast_2d(x)
    z = np.c_[x[:, 0], x[:, 1], x[:, 0]*x[:, 1]]
    j = np.zeros((len(x), 2, 3))
    j[:, 0, 0] = j[:, 1, 1] = 1
    j[:, 0, 2], j[:, 1, 2] = x[:, 1], x[:, 0]
    scores = np.c_[(x[:, 0]-1)**2, (x[:, 0]+1)**2]
    ds = np.zeros((len(x), 2, 2))
    ds[:, 0] = np.c_[2*(x[:, 0]-1), 2*(x[:, 0]+1)]
    w, dw = contact_weight_jets(scores, ds, width=.7)
    env = np.exp(-.2*np.sum(x*x, axis=1))
    de = -.4*x*env[:, None]
    return ResidualJets(z, j, env[:, None]*w,
                        de[:, :, None]*w[:, None]+env[:, None, None]*dw)


def test_kernel_derivatives_and_symmetry():
    x, y = np.array([[.3, -.2]]), np.array([[-.4, .6]])
    k = residual_covariance(jets(x), jets(y), length=.8)
    h = 1.e-5
    for i in range(2):
        dx = np.eye(2)[i:i+1]*h
        fd = (residual_covariance(jets(x+dx), jets(y), length=.8)[0]
              - residual_covariance(jets(x-dx), jets(y), length=.8)[0])/(2*h)
        assert_allclose(k[i+1], fd, atol=2.e-9)
    assert_allclose(k, residual_covariance(jets(y), jets(x), length=.8).T, atol=1.e-14)
    alljets = jets(np.r_[x, y])
    mat = residual_covariance(alljets, alljets, length=.8)
    assert np.linalg.eigvalsh(mat).min() > -1.e-12


def test_reference_path_and_group():
    j = jets([[.2, .1], [.5, -.3]])
    ref = ResidualJets(j.descriptors, j.derivatives, j.amplitudes,
                       j.amplitude_derivatives, j.descriptors, j.derivatives)
    assert_allclose(residual_covariance(ref, j, length=.8), 0, atol=1.e-14)
    # A closed interchange group averages both value and derivative observations.
    p = [[0, 1, 2], [1, 0, 2]]
    pj = ResidualJets(j.descriptors[:, p[1]], j.derivatives[:, :, p[1]],
                      j.amplitudes, j.amplitude_derivatives)
    assert_allclose(residual_covariance(j, j, length=.8, permutations=p),
                    residual_covariance(pj, j, length=.8, permutations=p), atol=1.e-14)


def test_joint_fit_block_cv_and_roundtrip():
    x = np.array([[-.5, .2], [.1, -.2], [.5, .4], [.8, -.1]])
    y = np.c_[np.sin(x[:, 0])+x[:, 1]**2, np.cos(x[:, 0]), 2*x[:, 1]]
    j = jets(x)
    fit = PartitionedResidualFit(j, y, length=.8, noise=1.e-3)
    cv = fit.leave_configuration_out()
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        separate = PartitionedResidualFit(j.subset(keep), y[keep], length=.8, noise=1.e-3)
        assert_allclose(cv[i], separate.predict(j.subset([i]))[0], atol=2.e-10)
    restored = PartitionedResidualFit.from_dict(fit.to_dict())
    assert_allclose(restored.predict(j), fit.predict(j))
    assert not restored.physical_field_qualified


def test_partition_derivative_and_no_hard_boundary_jump():
    x = np.array([[0., .1]])
    h = 1.e-6
    a = jets(x)
    fd = (jets(x+[[h, 0]]).amplitudes-jets(x-[ [h, 0]]).amplitudes)/(2*h)
    assert_allclose(a.amplitude_derivatives[:, 0], fd, atol=1.e-10)
    w, dw = contact_weight_jets([[1., 1.]], [[[2., -2.], [1., 1.]]], width=.1)
    assert_allclose(w.sum(1), 1)
    assert_allclose(dw.sum(2), 0, atol=1.e-15)


def test_native_basis_product_rule():
    from matrix_architect.partitioned_residual import partitioned_observation_design
    def evaluate(t):
        scores = np.array([[t*t, (t-1)**2]])
        w, dw = contact_weight_jets(scores, [[[2*t, 2*(t-1)]]], width=.2)
        design = np.array([[[t*t, np.sin(t)], [2*t, np.cos(t)]]])
        return partitioned_observation_design(design, w, dw)
    h = 1.e-6
    assert_allclose(evaluate(.3)[0, 1],
                    (evaluate(.3+h)[0, 0]-evaluate(.3-h)[0, 0])/(2*h), atol=1.e-10)
