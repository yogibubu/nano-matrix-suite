import numpy as np
import pytest

from matrix_rovib import fit_irc_exterior


def test_finite_irc_exterior_preserves_the_stationary_minimum():
    x = np.linspace(0.0, 3.0, 7)
    values = (0.002 + 0.0002 * x) * x**2
    options = dict(degree=1, held_out=[2, 4], sample_budget=7, tolerance_cm=1e-6)
    model = fit_irc_exterior(x, values, **options)
    dense = np.linspace(0.0, 3.0, 40)
    np.testing.assert_allclose(model.evaluate(dense), (0.002 + 0.0002 * dense) * dense**2)
    assert model.evaluate(0.0) == 0.0
    with pytest.raises(ValueError, match="beyond the electronic sample range"):
        model.evaluate(3.1)
    with pytest.raises(ValueError, match="budget"):
        fit_irc_exterior(x, values, **{**options, "sample_budget": 6})
    values[2] += 1e-5
    with pytest.raises(ValueError, match="held out"):
        fit_irc_exterior(x, values, **options)


def test_prescribed_inverse_power_limit_is_available_beyond_the_samples():
    def potential(x):
        t = x / (x + 3.0)
        w = 3.0 / (x + 3.0)
        return 0.02 * t**2 * sum(k * w**(k - 1) for k in range(1, 7))

    x = np.linspace(0.0, 3.0, 9)
    model = fit_irc_exterior(x, potential(x), degree=1, held_out=[2, 4, 6],
                             sample_budget=9, inverse_power=6, limit_hartree=0.02)
    tail = np.array([4.0, 10.0, 50.0])
    np.testing.assert_allclose(model.evaluate(tail), potential(tail), rtol=1e-12)
    assert model.metadata()["limit_hartree"] == 0.02


@pytest.mark.parametrize("power", [2, 4, 8, 12])
def test_wall_matches_value_and_slope_and_rises_at_boundary(power):
    x = np.linspace(0.0, 3.0, 7)
    model = fit_irc_exterior(x, 0.002 * x**2, degree=1, held_out=[2, 4], sample_budget=7)
    wall = model.with_wall(boundary=5.0, height_hartree=0.1, power=power)
    assert wall(3.0) == pytest.approx(0.018)
    assert wall(5.0) == pytest.approx(0.018 + 0.012 * 2 + 0.1)
    assert wall(4.0) == pytest.approx(0.018 + 0.012 + 0.1 * 0.5**power)
    with pytest.raises(ValueError, match="power must be even"):
        model.with_wall(boundary=5.0, height_hartree=0.1, power=5)
    eps = 1e-5
    assert (wall(3 + eps) - wall(3 - eps)) / (2 * eps) == pytest.approx(0.012, abs=3e-7)
    with pytest.raises(ValueError, match="beyond the declared grid"):
        wall(5.01)


def test_periodic_fourier_fit_wraps_both_directions():
    from matrix_rovib import fit_periodic_irc

    x = np.linspace(0.0, 3.0, 13)

    def truth(distance):
        angle = 2 * np.pi * distance / 3.0
        return 0.001 * np.cos(angle) - 0.0003 * np.sin(2 * angle)

    model, control = fit_periodic_irc(x, truth(x), order=2, held_out=[2, 5, 9], sample_budget=12)
    points = np.array([-4.4, -0.7, 0.0, 0.4, 3.4, 17.4])
    np.testing.assert_allclose(model(points), truth(points), atol=1e-14)
    assert control["max_held_out_error_cm"] < 1e-8


def test_one_reserved_wall_distance_is_acquired_only_if_needed():
    from matrix_rovib import solve_irc_with_wall_extension

    x = np.linspace(0.0, 1.0, 7)
    values = np.column_stack((0.002 * x**2, 0.003 * x**2))
    options = dict(boundary=3.0, height_hartree=0.1, power=4, degree=1,
                   held_out=[2, 4], sample_budget=8, extra_distance=2.0, probability_limit=0.01)
    acquired = []
    probabilities = iter([0.1, 0.0001])

    def evaluate(distance):
        acquired.append(distance)
        return np.array([0.002, 0.003]) * distance**2

    def solve(walls):
        return walls[0](1.5), next(probabilities)

    result, report = solve_irc_with_wall_extension(x, values, **options, solve=solve, evaluate_reserved=evaluate)
    assert acquired == [2.0]
    assert result == pytest.approx(0.002 * 1.5**2)
    assert report["additional_electronic_points"] == 2

    acquired.clear()
    result, report = solve_irc_with_wall_extension(
        x, values, **options, solve=lambda walls: (None, 0.005), evaluate_reserved=evaluate,
    )
    assert acquired == []
    assert report["additional_electronic_points"] == 0

    with pytest.raises(ValueError, match="still affects"):
        solve_irc_with_wall_extension(
            x, values, **options, solve=lambda walls: (None, 0.1), evaluate_reserved=evaluate,
        )
    assert acquired == [2.0]

    acquired.clear()
    with pytest.raises(ValueError, match="budget"):
        solve_irc_with_wall_extension(
            x, values, **{**options, "sample_budget": 7},
            solve=lambda walls: (None, 0.1), evaluate_reserved=evaluate,
        )
    assert acquired == []


def test_asymmetric_wall_adds_one_point_on_the_selected_side():
    from matrix_dvr import solve_irc_with_wall_extension

    x = np.linspace(0.0, 1.0, 7)
    values = np.column_stack((0.002 * x**2, 0.003 * x**2))
    acquired = []

    def solve(walls, extents):
        assert walls[0](1.5) > 0
        assert extents[0] == 1
        return extents, [0.002, 0.2 if extents[1] == 1 else 0.001]

    def evaluate(distance, sides):
        acquired.append((distance, sides))
        return [0.003 * distance**2]

    extents, report = solve_irc_with_wall_extension(
        x, values, boundary=3., height_hartree=.1, power=4, degree=1, held_out=[2, 4],
        sample_budget=8, extra_distance=2., probability_limit=.01, solve=solve,
        evaluate_reserved=evaluate, side_resolved=True,
    )
    assert extents == (1., 2.)
    assert acquired == [(2., (1,))]
    assert report["additional_electronic_points"] == 1


def test_periodic_sector_preserves_full_rotor_period():
    from matrix_dvr import fit_periodic_irc

    x = np.arange(13) / 12
    first = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    permutation = [0, 3, 1, 2]
    endpoint = first[[0, 2, 3, 1]]
    settings = dict(order=1, held_out=[2, 4], sample_budget=12, sector_repeats=3,
                    sector_endpoints=[first, endpoint], sector_permutation=permutation,
                    sector_species=['C', 'H', 'H', 'H'], sector_masses=[12, 1, 1, 1])
    potential, report = fit_periodic_irc(x, 0.001*np.cos(2*np.pi*x), **settings)
    assert report['period'] == 3
    assert report['sector_period'] == 1
    assert potential(2.2) == pytest.approx(potential(0.2))
    with pytest.raises(ValueError, match="identities"):
        fit_periodic_irc(x, 0.001*np.cos(2*np.pi*x), **{**settings, 'sector_masses':[12, 2, 1, 1]})


def test_delta_fit_with_independent_dissociation_limits():
    from matrix_dvr import fit_dvr_delta

    x = np.linspace(-4., 4., 9)
    t = x / np.sqrt(1 + x*x)
    low = -50. + .005*x*x
    delta = (0.014 + 0.002*t + .004*(1-t*t))
    potential, report = fit_dvr_delta(
        x, low, low+delta, order=0, held_out=[2, 6], sample_budget=9, inverse_power=2,
        asymptotic_limits=[.012, .016], center=0., scale=1., baseline=lambda _: -.1)
    np.testing.assert_allclose(potential(np.array([-1e6, 1e6])), [-.088, -.084], atol=1e-12)
    assert potential(0.) == pytest.approx(-.082, abs=1e-12)
    assert report['max_held_out_error_cm'] < 1e-8


def test_asymmetric_reserve_distances_are_independent():
    from matrix_dvr import solve_irc_with_wall_extension

    x = np.linspace(0., 1., 7)
    values = np.column_stack((.002*x*x, .003*x*x))
    requested = []

    def solve(walls, extents):
        return extents, [0.2 if extent == 1 else 0.001 for extent in extents]

    def evaluate(distances, sides):
        requested.append((distances, sides))
        return np.array([.002, .003])*np.asarray(distances)**2

    extents, _ = solve_irc_with_wall_extension(
        x, values, boundary=3., height_hartree=.1, power=4, degree=1, held_out=[2, 4],
        sample_budget=8, extra_distance=(2., 2.5), probability_limit=.01, solve=solve,
        evaluate_reserved=evaluate, side_resolved=True)
    assert extents == (2., 2.5)
    assert requested == [((2., 2.5), (0, 1))]


def test_periodic_delta_callback_only_requests_the_declared_unique_points():
    from matrix_dvr import fit_dvr_delta

    x = np.arange(9) / 8
    low = -50. + .005*np.cos(2*np.pi*x)
    requested = []

    def evaluate(s):
        requested.append(s)
        return -50. + .006*np.cos(2*np.pi*s)

    settings = dict(order=1, held_out=[2, 6], period=1.)
    with pytest.raises(ValueError, match="budget"):
        fit_dvr_delta(x, low, evaluate, sample_budget=7, **settings)
    assert requested == []
    fit, report = fit_dvr_delta(x, low, evaluate, sample_budget=8, **settings)
    assert requested == list(x[:-1])
    assert report['electronic_samples'] == 8
    assert fit(0.125) == pytest.approx(.001*np.cos(np.pi/4))
