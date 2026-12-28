"""Frozen-frame SOOP coordinates must survive Eckart gauge fixing."""

from pathlib import Path

import numpy as np

from matrix_smith import (
    build_eckart_constrained_gic_chart,
    build_gic_b_matrix,
    eckart_rovibrational_metric_first_from_b_prime,
    evaluate_gic_values,
    write_sonic_build_sections_from_cartesian,
)


ROOT = Path(__file__).resolve().parents[1]


def test_analytic_coordinate_two_jet_off_origin_with_mixed_directions(tmp_path):
    from matrix_dvr.eckart_jet import audit_coordinate_jet
    source = ROOT / "data/lcb26/geometries/PCS2/acetic_acid.xyz"
    definition = write_sonic_build_sections_from_cartesian(
        source, tmp_path / "acetic_acid.xyzin", source_kind="xyz", symmetrize=True,
    )
    reference = np.asarray(definition.reference_coordinates_angstrom)
    masses = np.array([12., 12., 1., 1., 1., 15.9949, 15.9949, 1.])
    chart = build_eckart_constrained_gic_chart(
        definition, reference, masses, tolerance=1e-12, max_iterations=80,
    )
    mapping = np.random.default_rng(81).normal(size=(definition.rank, 2)) * .08
    q = np.array([.02, -.03])
    position, first, second = chart.cartesian_jet(q, mapping)
    check = audit_coordinate_jet(
        lambda delta: chart.geometry_at_displacement_angstrom(mapping @ (q + delta)).ravel(),
        first, second, step=3e-4,
    )
    assert check['passed'], check
    b = np.asarray(build_gic_b_matrix(definition, coordinates_angstrom=position).rows)
    np.testing.assert_allclose(b @ first, mapping, atol=1e-12)
    np.testing.assert_allclose(chart.rigid_constraint_rows @ second.reshape(reference.size, -1),
                               0., atol=1e-12)


def test_soop_and_eckart_constraints_are_solved_together(tmp_path):
    source = ROOT / "data/lcb26/geometries/PCS2/acetic_acid.xyz"
    definition = write_sonic_build_sections_from_cartesian(
        source, tmp_path / "acetic_acid.xyzin", source_kind="xyz", symmetrize=True,
    )
    assert any(primitive.function == "SOOP" for primitive in definition.primitives)
    reference = np.asarray(definition.reference_coordinates_angstrom)
    masses = np.array([12.0, 12.0, 1.0, 1.0, 1.0, 15.9949, 15.9949, 1.0])
    chart = build_eckart_constrained_gic_chart(definition, reference, masses)
    displacement = np.zeros(definition.rank)
    displacement[-1] = 0.16
    position = chart.geometry_at_displacement_angstrom(displacement)
    values = evaluate_gic_values(definition, coordinates_angstrom=position)
    np.testing.assert_allclose(values - chart.reference_values, displacement, atol=1e-9)
    np.testing.assert_allclose(
        (masses[:, None] * (position - reference)).sum(axis=0),
        0, atol=1e-9,
    )
    center = np.average(reference, axis=0, weights=masses)
    np.testing.assert_allclose(
        np.sum(masses[:, None] * np.cross(reference - center, position - reference), axis=0),
        0, atol=1e-9,
    )
    h = 1e-4
    basis = np.eye(definition.rank)
    tangent = np.column_stack([
        ((chart.geometry_at_displacement_angstrom(h * axis)
          - chart.geometry_at_displacement_angstrom(-h * axis)) / (2 * h)).reshape(-1)
        for axis in basis
    ])
    np.testing.assert_allclose(chart.frozen_b_per_angstrom @ tangent,
                               np.eye(definition.rank), atol=2e-7)
    np.testing.assert_allclose(chart.eckart_projected_b_per_angstrom @ tangent,
                               np.eye(definition.rank), atol=2e-7)
    np.testing.assert_allclose(
        chart.eckart_projected_b_per_angstrom
        @ (chart.rigid_constraint_rows.T / np.repeat(masses, 3)[:, None]),
        0, atol=1e-10,
    )

    def b_at(position):
        return np.asarray(build_gic_b_matrix(
            definition, coordinates_angstrom=position,
        ).rows)

    cartesian_step = 1e-5
    b_prime = np.stack([
        (b_at(reference + cartesian_step * axis.reshape(reference.shape))
         - b_at(reference - cartesian_step * axis.reshape(reference.shape)))
        / (2 * cartesian_step)
        for axis in np.eye(reference.size)
    ], axis=-1)
    analytic = eckart_rovibrational_metric_first_from_b_prime(
        b_at(reference), b_prime, reference, masses,
        chart.rigid_constraint_rows,
    )

    def full_metric(step):
        position = chart.geometry_at_displacement_angstrom(step)
        tangent = np.linalg.solve(
            np.vstack((b_at(position), chart.rigid_constraint_rows)),
            np.vstack((np.eye(definition.rank), np.zeros((6, definition.rank)))),
        )
        centered = position - np.average(position, axis=0, weights=masses)
        rotations = np.column_stack([
            np.cross(axis, centered).reshape(-1) for axis in np.eye(3)
        ])
        vectors = np.column_stack((tangent, rotations))
        return np.linalg.inv(vectors.T @ (np.repeat(masses, 3)[:, None] * vectors))

    for mode in (0, definition.rank - 1):
        step = 1e-4 * np.eye(definition.rank)[mode]
        numeric = (full_metric(step) - full_metric(-step)) / (2e-4)
        np.testing.assert_allclose(analytic[:, :, mode], numeric, atol=2e-7)
