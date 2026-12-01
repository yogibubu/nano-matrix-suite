"""Independent interpolation and coordinate-covariance controls."""

import numpy as np
import pytest
from numpy.polynomial import polynomial as P
from matrix_trinity.spectroscopic_sampling import (
    quadraticized_map,
    strict_inverse,
    interval_nodes,
    periodic_nodes,
    inverse_kinetic_metric,
    plan_stretch_sampling,
)
from matrix_trinity.radial_interpolation import interpolate_c4, evaluate


def test_sixth_degree_interpolation_recovers_independent_nonstationary_polynomial():
    re = 2.1
    r = np.array([0.9, 1.4, re, 2.7, 3.3, 4.2])
    c = np.array([0.0, 0.02, 0.4, -0.1, 0.02, 0.015, -0.007])

    def energy(r):
        return P.polyval(1 - re / r, c)

    def gradient(r):
        return P.polyval(1 - re / r, P.polyder(c)) * re / r**2

    k2 = (2 * c[2] - 2 * c[1]) / re**2
    k3 = (6 * c[3] - 12 * c[2] + 6 * c[1]) / re**3
    k4 = (24 * c[4] - 72 * c[3] + 72 * c[2] - 24 * c[1]) / re**4
    model = interpolate_c4(
        r, energy(r), gradient(r), reference_radius=re, second=k2, third=k3, fourth=k4
    )
    check = np.linspace(r[0], r[-1], 1001)
    assert model["degree_per_interval"] == 6
    np.testing.assert_allclose(evaluate(model, check), energy(check), atol=2e-11)
    np.testing.assert_allclose(evaluate(model, check, 1), gradient(check), atol=2e-10)
    for knot in range(1, len(r) - 1):
        pieces = np.array(model["coefficients_hartree"])
        h = np.diff(model["x_knots"])
        for derivative in range(5):
            left = (
                P.polyval(1.0, P.polyder(pieces[knot - 1], derivative)) / h[knot - 1] ** derivative
            )
            right = P.polyval(0.0, P.polyder(pieces[knot], derivative)) / h[knot] ** derivative
            assert left == pytest.approx(right, abs=1e-6)
    with pytest.raises(ValueError, match="Outside acquired"):
        evaluate(model, [r[0] - 0.01])


def test_sampling_and_physical_kinetic_covariance_for_all_three_map_families():
    mapping = quadraticized_map(
        ("morse", "gaussian", "periodic"), alphas=[1.3, 0.8, 1.0], periods=[0.0, 0.0, 2 * np.pi]
    )
    q = np.array([0.2, -0.3, 0.4])
    u = mapping.forward(q)
    np.testing.assert_allclose(strict_inverse(mapping, u), q, atol=1e-13)
    g = np.array([[1.2, 0.1, 0.02], [0.1, 1.5, 0.03], [0.02, 0.03, 0.8]])
    gu = inverse_kinetic_metric(mapping, q, g)
    jacobian = 1 / mapping.covector_to_transformed(q, np.ones(3))
    velocity = np.array([0.2, -0.7, 0.4])
    assert (jacobian * velocity) @ np.linalg.solve(gu, jacobian * velocity) == pytest.approx(
        velocity @ np.linalg.solve(g, velocity), rel=1e-13
    )


def test_requested_points_are_never_rescaled_and_periodic_grid_covers_circle():
    mapping = quadraticized_map(("morse",), alphas=[2.0])
    with pytest.raises(ValueError, match="branch"):
        strict_inverse(mapping, [0.6])
    plan = interval_nodes(mapping, -0.2, 0.8, count=6)
    assert plan["count"] == 6
    assert plan["physical_nodes"][0] == -0.2
    assert plan["physical_nodes"][-1] == 0.8
    assert plan["physical_nodes"][2] == 0
    assert plan["branch_scaling_used"] is False
    periodic = quadraticized_map(("periodic",), periods=[2 * np.pi])
    with pytest.raises(ValueError, match="full period"):
        interval_nodes(periodic, -np.pi, np.pi)
    circle = periodic_nodes(2 * np.pi, count=6)
    assert len(set(circle["physical_nodes"])) == 6
    assert circle["full_period"]


def test_target_level_sets_domain_independently_of_sampling_variable():
    ref = dict(
        equilibrium_bohr=1.74,
        mass_electron=1743.0,
        second_hartree_bohr2=0.613,
        third_hartree_bohr3=-2.1,
        maximum_v=5,
    )
    a = plan_stretch_sampling(sampling_variable="inverse_distance", **ref)
    b = plan_stretch_sampling(sampling_variable="quadraticized", **ref)
    assert a["domain_bohr"] == b["domain_bohr"]
    assert a["radii_bohr"][0] == b["radii_bohr"][0]
    assert a["radii_bohr"][-1] == b["radii_bohr"][-1]
    assert a["point_count"] == b["point_count"] == 6
    assert a["radii_bohr"][1] != b["radii_bohr"][1]
    assert not b["selection_uses_experiment"]


def test_radial_interpolation_rejects_an_extra_well_before_variational_use():
    re = 2.1
    x = np.array([-0.15, -0.08, 0.0, 0.08, 0.2, 0.3])
    r = re / (1 - x)
    c = np.array([0.0, 0.0, 0.04, -0.4, 1.0])
    E = P.polyval(x, c)
    G = P.polyval(x, P.polyder(c)) * re / r**2
    k2 = 2 * c[2] / re**2
    k3 = (6 * c[3] - 12 * c[2]) / re**3
    k4 = (24 * c[4] - 72 * c[3] + 72 * c[2]) / re**4
    with pytest.raises(ValueError, match="single-well"):
        interpolate_c4(r, E, G, reference_radius=re, second=k2, third=k3, fourth=k4)
