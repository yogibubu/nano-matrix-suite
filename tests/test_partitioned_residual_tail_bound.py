import numpy as np
import pytest
from matrix_architect.partitioned_residual import ResidualJets, PartitionedResidualFit


@pytest.mark.parametrize('reference', [False, True])
@pytest.mark.parametrize('permutations', [None, [[0, 1], [1, 0]]])
def test_global_slice_bound_includes_gradient_data_and_reference(reference, permutations):
    rng = np.random.default_rng(792)
    z = rng.normal(size=(7, 2))
    dz = rng.normal(size=(7, 1, 2))
    a = rng.uniform(.1, 1., size=(7, 2))
    da = rng.normal(size=(7, 1, 2))
    ref = z*.2 if reference else None
    dref = dz*.2 if reference else None
    jets = ResidualJets(z, dz, a, da, ref, dref)
    fit = PartitionedResidualFit(jets, rng.normal(size=(7, 2)),
        length=.8, noise=.03, permutations=permutations)
    fixed = .37
    q = np.c_[np.linspace(-8, 8, 601), np.full(601, fixed)]
    qa = rng.uniform(-1, 1, size=(601, 2))
    qa *= 2/np.maximum(np.sum(abs(qa), axis=1), 1)[:, None]
    query = ResidualJets(q, np.zeros((601, 1, 2)), qa, np.zeros((601, 1, 2)))
    bound = fit.descriptor_slice_bound([1], [fixed], amplitude_l1_bound=2.)
    assert np.max(abs(fit.predict(query)[:, 0])) <= bound*(1+1.e-12)
    assert fit.descriptor_slice_bound([1], [fixed], amplitude_l1_bound=0.) == 0.


def test_reject_invalid_slice():
    jets = ResidualJets(np.zeros((2, 2)), np.ones((2, 1, 2)),
                        np.ones((2, 1)), np.zeros((2, 1, 1)))
    fit = PartitionedResidualFit(jets, np.ones((2, 2)), length=1., noise=.1)
    with pytest.raises(ValueError):
        fit.descriptor_slice_bound([1, 1], [0., 0.], amplitude_l1_bound=1.)
