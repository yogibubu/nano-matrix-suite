import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from matrix_architect.capture_batch import mapped_sites, _neural_values


def test_mapped_site_recipes_transform_with_the_atoms():
    x = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
    recipes = [dict(kind='axis', origin=0, axis=1, distance_angstrom=.35),
        dict(kind='bisector_normal', origin=0, axis=1, plane=2,
             bisector=-1/np.sqrt(3), normal=np.sqrt(2/3), distance_angstrom=.35),
        dict(kind='transverse_ring', origin=0, axis=1, plane=2,
             angle=.37, distance_angstrom=.35)]
    rotation = Rotation.from_rotvec([.3, -.7, .2]).as_matrix()
    shift = np.array([2., -1., .3])
    np.testing.assert_allclose(mapped_sites(x@rotation.T+shift, recipes),
        mapped_sites(x, recipes)@rotation.T+shift, atol=1.e-14)


def test_flux_neural_value_block_matches_existing_full_jet_owner():
    torch = pytest.importorskip('torch')
    from matrix_architect.neural_residual import ReferencePreservingNeuralResidual
    model = ReferencePreservingNeuralResidual([0., 0.], [1., 1.], outputs=2,
        permutations=[[0, 1], [1, 0]])
    with torch.no_grad():
        model.network[-1].weight.fill_(.07)
        model.network[-1].bias.copy_(torch.tensor([.1, -.2]))
    z = np.random.default_rng(726).normal(size=(21, 2))
    actual = _neural_values(model.to_dict(), z)
    expected, _ = model._values_and_derivatives(torch.as_tensor(z))
    np.testing.assert_allclose(actual, expected.detach().numpy(), atol=1.e-15)
