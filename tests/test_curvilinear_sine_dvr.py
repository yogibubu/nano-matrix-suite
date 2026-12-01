import numpy as np
from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
from matrix_dvr.triatomic_chart import valence_triatomic_metric
from matrix_dvr.full_metric import KINETIC_CM_AMU_ANGSTROM2


def test_odd_sine_dvr_has_positive_kinetic_spectrum():
    operator = CurvilinearSineDVR(
        [[0.0, 2.0]],
        [7],
        [18],
        lambda q: np.ones((len(q), 1, 1)),
        lambda q: np.zeros((len(q), 1)),
        lambda q: np.zeros(len(q)),
    )
    solved = operator.solve(levels=4)
    np.testing.assert_allclose(
        solved["energies_cm"], 0.5 * (np.arange(1, 5) * np.pi / 2) ** 2, rtol=2e-13, atol=1e-12
    )
    assert max(solved["residuals_cm"]) < 1e-10


def test_volume_connection_and_full_triatomic_metric():
    q = np.array([[0.96, 0.96, 1.82], [1.1, 0.9, 2.0]])
    m = np.array([15.99491462, 1.00782503, 1.00782503])
    result = valence_triatomic_metric(q, m)
    r, s, t = q.T
    c = np.cos(t)
    si = np.sin(t)
    expected = np.zeros((len(q), 3, 3))
    a = 1 / m[0] + 1 / m[1]
    b = 1 / m[0] + 1 / m[2]
    expected[:, 0, 0] = a
    expected[:, 1, 1] = b
    expected[:, 0, 1] = expected[:, 1, 0] = c / m[0]
    expected[:, 0, 2] = expected[:, 2, 0] = -si / (m[0] * s)
    expected[:, 1, 2] = expected[:, 2, 1] = -si / (m[0] * r)
    expected[:, 2, 2] = a / r**2 + b / s**2 - 2 * c / (m[0] * r * s)
    np.testing.assert_allclose(
        result["kinetic_cm"], KINETIC_CM_AMU_ANGSTROM2 * expected, rtol=3e-14, atol=1e-12
    )
    ratio = np.sqrt(np.linalg.det(result["full_covariant_metric"])) / result["volume_density"]
    np.testing.assert_allclose(ratio, ratio[0], rtol=2e-14)


def test_radial_volume_connection_cancels_in_flat_representation():
    operator = CurvilinearSineDVR(
        [[1.0, 3.0]],
        [8],
        [40],
        lambda q: np.ones((len(q), 1, 1)),
        lambda q: 2 / q,
        lambda q: np.zeros(len(q)),
    )
    result = operator.solve(levels=3)
    np.testing.assert_allclose(
        result["energies_cm"], 0.5 * (np.arange(1, 4) * np.pi / 2) ** 2, rtol=2e-12, atol=1e-11
    )


def test_tensor_action_matches_independent_full_weak_form():
    from matrix_dvr.sine_galerkin import sine_product_quadrature
    from scipy.fft import dstn

    bounds = [[0.5, 1.7], [0.8, 2.1]]
    counts = (4, 3)
    quadrature = (13, 12)
    full = sine_product_quadrature(bounds, counts, quadrature)
    q = full["points"]
    ng = len(q)
    metric = np.zeros((ng, 2, 2))
    metric[:, 0, 0] = 1 + 0.1 * q[:, 0] ** 2
    metric[:, 1, 1] = 1.2 + 0.2 * q[:, 1] ** 2
    metric[:, 0, 1] = metric[:, 1, 0] = 0.05 * np.cos(q.sum(axis=1))
    grad = np.tile([0.3, -0.2], (ng, 1))
    v = (q * q).sum(axis=1)
    derivatives = (1j * full["momenta"]).real - 0.5 * grad[:, :, None] * full["values"][:, None, :]
    expected = 0.5 * np.einsum("gia,gij,gjb->ab", derivatives, metric, derivatives, optimize=True)
    expected += full["values"].T @ (v[:, None] * full["values"])
    transform = dstn(np.eye(12).reshape(4, 3, 12), type=1, norm="ortho", axes=(0, 1)).reshape(
        12, 12
    )
    operator = CurvilinearSineDVR(bounds, counts, quadrature, metric, grad, v)
    actual = operator @ np.eye(12)
    np.testing.assert_allclose(actual, transform @ expected @ transform, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(actual, actual.T, rtol=1e-13, atol=1e-12)
