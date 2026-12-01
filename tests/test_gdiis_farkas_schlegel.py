"""Independent checks of PCCP 2002, 4, 11–15, equations (6), (8), (9)."""
import numpy as np
import pytest

from matrix_link.gdiis_farkas_schlegel import coefficients, controlled_step


def test_limited_memory_residual_inverse_is_linear_even_for_tiny_gradients():
    from matrix_link.optimizer_limited_memory import LimitedMemoryBFGS
    state = LimitedMemoryBFGS(2)
    diagonal = np.array([2., 3.])
    def action(v):
        return -state.direction(v, initial_inverse_action=lambda x: diagonal*x,
                                enforce_descent=False).step
    for scale in (1., 1.e-12):
        rhs = scale*np.array([1., -2.])
        np.testing.assert_allclose(action(rhs), diagonal*rhs, rtol=1.e-14, atol=0.)


def two_point_candidate(candidate):
    # Orthogonal, unit residuals give c1=c2=1/2 independently of the code.
    return [(2*np.asarray(candidate) + [1., 1.], 0., np.array([0., 1.])),
            (np.zeros(2), 0., np.array([1., 0.]))]


@pytest.mark.parametrize("radius", [1., .001])
def test_dense_reference_matches_restricted_rfo_shift(monkeypatch, radius):
    from types import SimpleNamespace
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _geometric_trust_region_step, _safeguarded_gdiis_step
    import matrix_link.gdiis_farkas_schlegel as fs
    hessian = np.diag([.5, .8, 1.1])
    metric = np.diag([2., 3., 4.])
    gradient = np.array([.12, -.08, .03])
    settings = OptimizerSettings()
    proposal = _geometric_trust_region_step(
        SimpleNamespace(coordinate_model=SimpleNamespace(kind="sonic")),
        SimpleNamespace(coordinates_angstrom=np.zeros((1, 3))),
        np.zeros(3), hessian, gradient, radius, settings, metric=metric,
    )
    def capture(history, q, g, inverse_action, **kwargs):
        np.testing.assert_allclose(-inverse_action(g), proposal.step, rtol=1.e-10, atol=1.e-12)
        return fs.ControlledStep(None, "verified", 1, 0)
    monkeypatch.setattr(fs, "controlled_step", capture)
    _safeguarded_gdiis_step([], np.zeros(3), gradient, hessian, settings,
                           metric=metric, damping=proposal.damping_shift)


def test_dense_adapter_selects_nearby_points_from_a_larger_archive(monkeypatch):
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _safeguarded_gdiis_step
    import matrix_link.gdiis_farkas_schlegel as fs

    current = np.zeros(2)
    history = [(np.array([0.10, 0.0]), 0.0, np.array([1.0, 0.0]))]
    history.extend(
        (np.array([8.0 + index, 0.0]), 0.0, np.array([1.0, 0.0]))
        for index in range(5)
    )
    history.append((current.copy(), 0.0, np.array([1.0, 0.0])))
    captured = {}

    def capture(records, q, g, inverse_action, **kwargs):
        captured["points"] = [record[0].copy() for record in records]
        return fs.ControlledStep(None, "verified", len(records), 0)

    monkeypatch.setattr(fs, "controlled_step", capture)
    settings = OptimizerSettings(gdiis_history=3, gdiis_geometry_window_factor=5.0)
    result = _safeguarded_gdiis_step(
        history, current, np.array([1.0, 0.0]), np.eye(2), settings
    )

    assert len(captured["points"]) == 2
    assert any(np.allclose(point, [0.10, 0.0]) for point in captured["points"])
    assert any(np.allclose(point, current) for point in captured["points"])
    assert "geometry_qualified" in result.status


@pytest.mark.parametrize("cosine,accepted", [(0.971, True), (0.969, False), (-.1, False)])
def test_two_point_published_direction_cutoff(cosine, accepted):
    candidate = np.array([-cosine, np.sqrt(1-cosine*cosine)])
    result = controlled_step(two_point_candidate(candidate), np.zeros(2), np.array([1., 0.]),
                            lambda g: g, max_history=6)
    assert (result.step is not None) == accepted
    assert result.discarded_points == (1 if cosine < 0 else 0)
    if accepted:
        np.testing.assert_allclose(result.step, candidate)


def test_length_limit_is_ten_reference_steps():
    result = controlled_step(two_point_candidate([-10.01, 0.]), np.zeros(2), np.array([1., 0.]),
                            lambda g: g, max_history=6)
    assert result.step is None
    assert "criterion_b" in result.status
    assert result.discarded_points == 0


def test_incremental_selector_retains_last_good_and_prunes_only_reversal():
    history = [(np.array([8., 0., 1.]), 0., np.array([0., 0., 1.])),
               (np.array([-1., 1., 0.]), 0., np.array([0., 1., 0.])),
               (np.zeros(3), 0., np.array([1., 0., 0.]))]
    result = controlled_step(history, np.zeros(3), history[-1][2], lambda g: g, max_history=6)
    np.testing.assert_allclose(result.step, [-1., 0., 0.])
    assert result.used_points == 2
    assert result.discarded_points == 1


def test_singular_added_point_does_not_erase_retained_history():
    history = two_point_candidate([-1., 0.])
    history.insert(0, history[0])
    result = controlled_step(history, np.zeros(2), history[-1][2], lambda g: g, max_history=6)
    np.testing.assert_allclose(result.step, [-1., 0.])
    assert result.used_points == 2
    assert result.discarded_points == 0


@pytest.mark.parametrize("scale", [1.e-12, 1., 1.e12])
def test_equation_nine_common_smallest_norm_scaling(scale):
    c, status = coefficients(scale*np.diag([1., 2.]))
    assert status == "ok"
    np.testing.assert_allclose(c, [.8, .2])


@pytest.mark.parametrize("errors,reason", [
    ([[1., 0.], [1.01, .001]], "criterion_c"),
    ([[1., 0.], [2., 1.e-5]], "criterion_d"),
])
def test_published_extrapolation_and_stability_limits(errors, reason):
    c, status = coefficients(np.asarray(errors))
    assert c is None
    assert status == reason


def test_dense_adapter_uses_one_rfo_shift_for_all_residuals():
    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _safeguarded_gdiis_step
    history = [(np.array([1., 0.]), .5, np.array([1., 0.])),
               (np.array([0., 1.]), .5, np.array([0., 1.]))]
    result = _safeguarded_gdiis_step(history, history[-1][0], history[-1][2], np.eye(2), OptimizerSettings())
    # Lowest eigenvalue of [[I,g],[g.T,0]] is (1-sqrt(5))/2.
    inverse = 2/(1+np.sqrt(5))
    expected = np.array([.5*(1-inverse), .5*(1-inverse)-1])
    np.testing.assert_allclose(result.step, expected)


def test_operator_and_dense_inverse_select_identical_step():
    from scipy.sparse.linalg import LinearOperator, cg
    matrix = np.diag([1., 2.])
    operator = LinearOperator((2, 2), matvec=lambda x: matrix @ x)
    history = two_point_candidate([-1., 0.])
    # Preserve the same unit residuals under the nontrivial Hessian.
    history = [(q, e, matrix @ g) for q, e, g in history]
    direct = controlled_step(history, np.zeros(2), history[-1][2],
                             lambda x: np.linalg.solve(matrix, x), max_history=6)
    iterative = controlled_step(history, np.zeros(2), history[-1][2],
                                lambda x: cg(operator, x, rtol=1.e-12)[0], max_history=6)
    assert direct.status == iterative.status
    assert direct.discarded_points == iterative.discarded_points
    np.testing.assert_allclose(direct.step, iterative.step)


@pytest.mark.parametrize("n,cutoff", list(enumerate(
    [.97, .84, .71, .67, .62, .56, .49, .41, 0.], start=2)))
@pytest.mark.parametrize("offset", [-1.e-4, 1.e-4])
def test_all_published_direction_thresholds(n, cutoff, offset):
    current = np.zeros(n)
    gradients = np.eye(n)
    records = [(current, 0., gradients[0])]
    total = -gradients[0].copy()
    for k in range(2, n+1):
        target = -gradients[0].copy()
        if k == n:
            cosine = cutoff + offset
            target[0] = -cosine
            target[1] = np.sqrt(1-cosine*cosine)
        q = k*target - total + gradients[k-1]
        records.append((q, 0., gradients[k-1]))
        total += q - gradients[k-1]
    result = controlled_step(list(reversed(records)), current, gradients[0], lambda g: g, max_history=n)
    assert result.used_points == (n if offset > 0 else n-1)
    if offset > 0:
        np.testing.assert_allclose(result.step, target, atol=1.e-14)
