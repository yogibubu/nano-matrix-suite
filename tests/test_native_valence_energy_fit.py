"""Native finite-energy fit tests; no electronic calculations."""

import numpy as np
import pytest
from matrix_dvr.internal_tree import InternalTreeChart
from matrix_architect.native_valence_energy_fit import (
    NativeValenceEnergySurface,
    fit_native_valence_energies,
)
from matrix_architect.asymptotic_pic import AsymptoticPicCorrection, AsymptoticPicFactor


def fixture():
    chart = InternalTreeChart((0, 1, 2), ((), (0,), (0, 1)))
    q = np.array([1.0, 1.0, 1.8])
    g = np.array([0.001, 0.001, -0.002])
    h = np.array([[1.8, 0.03, 0.04], [0.03, 1.8, 0.04], [0.04, 0.04, 0.15]])
    correction = AsymptoticPicCorrection(0.02, (AsymptoticPicFactor(2, "native", 3),))
    return chart, q, g, h, NativeValenceEnergySurface(chart.primitives, q, g, h, 2.0, [correction])


def test_reference_gradient_hessian_are_preserved():
    chart, q, g, h, surface = fixture()
    step = 2e-5
    energy = lambda x: surface.energy(chart.geometry(x))
    offsets = np.eye(3) * step
    numerical_g = [(energy(q + d) - energy(q - d)) / (2 * step) for d in offsets]
    numerical_h = np.array(
        [
            [
                (energy(q + a + b) - energy(q + a - b) - energy(q - a + b) + energy(q - a - b))
                / (4 * step**2)
                for b in offsets
            ]
            for a in offsets
        ]
    )
    np.testing.assert_allclose(numerical_g, g, atol=1e-8)
    np.testing.assert_allclose(numerical_h, h, atol=1e-7)


def test_portable_surface_round_trip_and_exchange(tmp_path):
    chart, q, _, _, surface = fixture()
    path = tmp_path / "surface.json"
    surface.save(path)
    restored = NativeValenceEnergySurface.load(path)
    for delta in ([0.1, -0.07, 0.13], [0.2, 0.05, -0.3]):
        displaced = q + delta
        e = surface.energy(chart.geometry(displaced))
        assert restored.energy(chart.geometry(displaced)) == pytest.approx(e, abs=1e-15)
        assert surface.energy(chart.geometry(displaced[[1, 0, 2]])) == pytest.approx(e, abs=1e-15)


def test_energy_only_fit_recovers_existing_native_function():
    chart, q, g, h, surface = fixture()
    points = q + np.random.default_rng(19).uniform(-0.12, 0.12, (40, 3))
    geometries = np.array([chart.geometry(x) for x in points])
    fitted, report = fit_native_valence_energies(
        chart.primitives,
        q,
        g,
        h,
        geometries,
        surface.energies(geometries),
        permutations=[(1, 0, 2)],
        radial_exponent=2.0,
    )
    assert report["training_passed"]
    assert report["training_max_error_cm"] < 1e-9
    assert not report["physical_field_qualified"]
    assert not report["higher_QM_derivative_targets_used"]
    unseen = chart.geometry(q + [0.08, -0.03, -0.09])
    assert fitted.energy(unseen) == pytest.approx(surface.energy(unseen), abs=1e-13)


def test_dissociation_suppresses_angle_and_coupling_terms():
    chart, q, _, _, surface = fixture()
    first = surface.energy(chart.geometry([100.0, 1.0, 0.8]))
    second = surface.energy(chart.geometry([100.0, 1.0, 2.7]))
    assert first > 0
    assert first == pytest.approx(second, abs=1e-14)
    assert surface.energy(chart.geometry([0.1, 1.0, 1.8])) > 100.0


@pytest.mark.parametrize("bond_form", ["inverse_distance", "native"])
def test_three_coordinate_fit_and_family_axis_extension(bond_form):
    chart, q, g, h, parent = fixture()
    corrections = [
        AsymptoticPicCorrection(0.4, (AsymptoticPicFactor(2, "native", 6),)),
        AsymptoticPicCorrection(
            0.2, tuple(AsymptoticPicFactor(i, "native" if i == 2 else bond_form) for i in range(3))
        ),
    ]
    surface = NativeValenceEnergySurface(chart.primitives, q, g, h, 2.0, corrections)
    points = q + np.random.default_rng(71).uniform(-0.15, 0.15, (60, 3))
    geometries = np.array([chart.geometry(x) for x in points])
    fitted, report = fit_native_valence_energies(
        chart.primitives,
        q,
        g,
        h,
        geometries,
        surface.energies(geometries),
        permutations=[(1, 0, 2)],
        maximum_active_primitives=3,
        axis_degrees_by_kind={"bond": (5,), "angle": (5, 6)},
        bond_correction_form=bond_form,
        radial_exponent=2.0,
    )
    assert report["linear_parameters_identified"]
    assert report["linear_nullity"] == 0
    assert report["training_max_error_cm"] < 1e-8
    unseen = chart.geometry(q + [0.06, -0.08, 0.12])
    assert fitted.energy(unseen) == pytest.approx(surface.energy(unseen), abs=1e-12)


def test_axis_family_contract_rejects_ambiguous_or_absent_declarations():
    chart, q, g, h, surface = fixture()
    xyz = np.array([chart.geometry(q + [0.1, 0.02, -0.1])])
    with pytest.raises(ValueError, match="not both"):
        fit_native_valence_energies(
            chart.primitives,
            q,
            g,
            h,
            xyz,
            [0.0],
            axis_degrees=(5,),
            axis_degrees_by_kind={"angle": (6,)},
        )
    with pytest.raises(ValueError, match="absent"):
        fit_native_valence_energies(
            chart.primitives, q, g, h, xyz, [0.0], axis_degrees_by_kind={"dihedral": (5,)}
        )


def test_spf_radial_series_uses_existing_zaff_owner_without_radial_damping(tmp_path):
    from matrix_zaff.radial import SPFStretchPotential

    chart, q, g, h, _ = fixture()
    corrections = [
        AsymptoticPicCorrection(c, (AsymptoticPicFactor(0, "inverse_distance", n),))
        for n, c in [(3, -0.3), (4, 0.2), (5, 0.04), (6, 0.06)]
    ]
    surface = NativeValenceEnergySurface(
        chart.primitives, q, g, h, 1.0, corrections, radial_representation="spf_inverse_distance"
    )
    c2 = (h[0, 0] + 2 * g[0] / q[0]) / 2
    radial = SPFStretchPotential(
        q[0],
        (c2 * q[0] ** 2, -0.3 * q[0] ** 3, 0.2 * q[0] ** 4, 0.04 * q[0] ** 5, 0.06 * q[0] ** 6),
    )
    for radius in [0.65, 0.9, 1.0, 1.3, 2.0, 10.0]:
        displaced = q.copy()
        displaced[0] = radius
        xyz = chart.geometry(displaced)
        e, gx = surface.energy_gradient(xyz)
        expected = radial.derivatives(radius)
        assert e == pytest.approx(expected.energy + g[0] * q[0] * (1 - q[0] / radius), abs=1e-13)
        grad = chart.cartesian_jet(xyz)["tangent"].T @ gx.ravel()
        assert grad[0] == pytest.approx(expected.first + g[0] * q[0] ** 2 / radius**2, abs=1e-12)
    path = tmp_path / "spf.json"
    surface.save(path)
    loaded = NativeValenceEnergySurface.load(path)
    assert loaded.radial_representation == "spf_inverse_distance"
    assert loaded.energy(xyz) == pytest.approx(e, abs=1e-14)


def test_spf_preserves_reference_quadratic_and_fits_finite_energies():
    chart, q, g, h, _ = fixture()
    surface = NativeValenceEnergySurface(
        chart.primitives, q, g, h, 1.0, radial_representation="spf_inverse_distance"
    )
    step = 2e-5
    derivatives = lambda point: (
        chart.cartesian_jet(chart.geometry(point))["tangent"].T
        @ surface.energy_gradient(chart.geometry(point))[1].ravel()
    )
    np.testing.assert_allclose(derivatives(q), g, atol=1e-13)
    numerical_h = np.column_stack(
        [(derivatives(q + d) - derivatives(q - d)) / (2 * step) for d in np.eye(3) * step]
    )
    np.testing.assert_allclose(numerical_h, h, atol=1e-7)
    points = q + np.random.default_rng(17).uniform(-0.15, 0.15, (50, 3))
    xyz = np.array([chart.geometry(v) for v in points])
    fitted, report = fit_native_valence_energies(
        chart.primitives,
        q,
        g,
        h,
        xyz,
        surface.energies(xyz),
        permutations=[(1, 0, 2)],
        maximum_active_primitives=3,
        axis_degrees=(5, 6),
        radial_representation="spf_inverse_distance",
    )
    assert report["radial_exponent"] == 1.0
    assert not report["radial_exponent_fitted"]
    assert report["training_max_error_cm"] < 1e-8
    np.testing.assert_allclose(fitted.energies(xyz), surface.energies(xyz), atol=1e-13)


def test_spf_shape_regularization_preserves_four_jet_and_protected_energies():
    from matrix_architect.native_valence_energy_fit import regularize_spf_radial_monotonicity

    chart, q, g, h, _ = fixture()
    corrections = [
        AsymptoticPicCorrection(c, (AsymptoticPicFactor(i, "inverse_distance", n),))
        for i in [0, 1]
        for n, c in [(3, -0.2), (4, -0.31), (5, -0.25), (6, -0.28)]
    ]
    original = NativeValenceEnergySurface(
        chart.primitives, q, g, h, 1.0, corrections, radial_representation="spf_inverse_distance"
    )
    points = np.tile(q, (5, 1))
    points[:, 0] += [-0.3, -0.15, 0.0, 0.2, 0.5]
    xyz = np.array([chart.geometry(v) for v in points])
    corrected, report = regularize_spf_radial_monotonicity(original, xyz)
    assert report["attempts"][-1]["passed"]
    assert report["reference_derivatives_preserved_through"] == 4
    assert report["maximum_allowed_change_cm"] == 5.0
    assert report["attempts"][-1]["maximum_protected_energy_change_cm"] <= 5.0
    assert not report["excluded_energies_used"]
    for row in report["attempts"][-1]["radial_checks"]:
        assert row["minima"] == 1 and row["maxima"] == 0
        assert row["positive_even_leading_term"]
    for index in [0, 1]:
        np.testing.assert_allclose(
            [corrected._radial_series[index].get(n, 0.0) for n in range(5)],
            [original._radial_series[index].get(n, 0.0) for n in range(5)],
            atol=0.0,
        )
    # The initially negative sixth-degree leading term was physically unbounded.
    assert original.energy(chart.geometry([0.01, 1.0, 1.8])) < 0
    assert corrected.energy(chart.geometry([0.01, 1.0, 1.8])) > 0
