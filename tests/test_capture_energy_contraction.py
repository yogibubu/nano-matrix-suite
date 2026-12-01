"""Independent full value/derivative kernel vs the flux-only contraction."""
import numpy as np
import pytest
from matrix_architect.partitioned_residual import ResidualJets, PartitionedResidualFit


@pytest.mark.parametrize('reference', [False, True])
@pytest.mark.parametrize('permutations', [None, [[0, 1], [1, 0]]])
def test_energy_only_retains_training_derivatives(reference, permutations):
    rng = np.random.default_rng(8234)
    z = rng.normal(size=(8, 2))
    dz = rng.normal(size=(8, 3, 2))
    a = rng.normal(size=(8, 2))
    da = rng.normal(size=(8, 3, 2))
    jets = ResidualJets(z, dz, a, da, z*.3 if reference else None,
                         dz*.3 if reference else None)
    fit = PartitionedResidualFit(jets, rng.normal(size=(8, 4)),
        length=.8, noise=.03, permutations=permutations)
    q, qa = rng.normal(size=(17, 2)), rng.normal(size=(17, 2))
    query = ResidualJets(q, rng.normal(size=(17, 2, 2)), qa,
                         rng.normal(size=(17, 2, 2)))
    np.testing.assert_allclose(fit.energy_values(q, qa), fit.predict(query)[:, 0],
                                atol=1.e-11, rtol=1.e-11)
