from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matrix_chem import read_oracle_coordinate_atlas_contract
from matrix_core import read_sectioned_lines, section_content
from matrix_fragments import read_fragment_records
from matrix_gaussian import (
    validate_gaussian_readallgic_input,
    write_gicforge_gaussian_input,
)
from matrix_oracle import analyze_structure
from matrix_smith import (
    build_gic_b_matrix,
    evaluate_gic_values,
    GICForgeContractError,
    write_sonic_build_sections_from_cartesian,
)
from matrix_smith.numerics import _analytic_b_row
from matrix_zaff.primitive_second_derivative import analytic_primitive_second_derivative


def _write_xyz(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _normalized_condition(definition) -> float:
    rows = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    norms = np.linalg.norm(rows, axis=1)
    singular = np.linalg.svd(rows / norms[:, None], compute_uv=False)
    return float(singular[0] / singular[-1])


def test_oracle_materializes_isolated_hydrogen_before_validation(tmp_path: Path) -> None:
    source = _write_xyz(
        tmp_path / "dissociative_h.xyz",
        """3
CH plus dissociating H
C 0.00 0.00 0.00
H 1.08 0.00 0.00
H 4.00 1.50 0.00
""",
    )
    target = tmp_path / "dissociative_h.xyzin"

    result = analyze_structure(source, target)
    fragments = read_fragment_records(target)
    validation = section_content(read_sectioned_lines(target), "VALIDATION")

    assert result.status == "PASS"
    assert "STATUS PASS" in validation
    assert tuple(fragment.atoms for fragment in fragments) == ((1, 2), (3,))


def test_standalone_smith_uses_atlas_pose_chart_for_unclassified_singleton_h(
    tmp_path: Path,
) -> None:
    source = _write_xyz(
        tmp_path / "dissociative_h.xyz",
        """3
CH plus dissociating H
C 0.00 0.00 0.00
H 1.08 0.00 0.00
H 4.00 1.50 0.00
""",
    )
    target = tmp_path / "dissociative_h.xyzin"

    definition = write_sonic_build_sections_from_cartesian(source, target)

    assert definition.fragment_mode == "SPECIAL_COORDINATES"
    assert definition.rank == definition.target_rank == len(definition.gics) == 3
    assert definition.pseudo_bonds == ()
    assert sum(gic.family == "FRAG_TRANSLATION" for gic in definition.gics) == 1
    assert sum(gic.family == "FRAG_DISTANCE" for gic in definition.gics) == 1
    assert tuple(fragment.atoms for fragment in read_fragment_records(target)) == ((1, 2), (3,))
    assert "STATUS PASS" in section_content(read_sectioned_lines(target), "VALIDATION")


def test_linear_fragments_use_dimension_aware_atlas_pose_chart(
    tmp_path: Path,
) -> None:
    source = _write_xyz(
        tmp_path / "linear_fragments.xyz",
        """4
two linear fragments
H 0.00 0.00 0.00
H 0.74 0.00 0.00
H 3.00 1.00 0.00
H 3.00 1.74 0.00
""",
    )

    definition = write_sonic_build_sections_from_cartesian(
        source,
        tmp_path / "linear_fragments.xyzin",
    )

    assert definition.fragment_mode == "SPECIAL_COORDINATES"
    assert definition.rank == definition.target_rank == len(definition.gics) == 6
    assert definition.pseudo_bonds == ()
    atlas = read_oracle_coordinate_atlas_contract(
        tmp_path / "linear_fragments.xyzin"
    )
    assert tuple(body.dimension for body in atlas.bodies) == ("LINEAR", "LINEAR")
    assert {body.pose_chart for body in atlas.bodies} == {
        "QUATERNION",
        "AXIS_AXIS_STEREOGRAPHIC",
    }
    assert sum(primitive.function == "FLIN_TRANS" for primitive in definition.primitives) == 1
    assert sum(primitive.function == "FC_DIST" for primitive in definition.primitives) == 1
    assert sum(primitive.function == "FAXIS" for primitive in definition.primitives) == 2
    assert _normalized_condition(definition) < 10.0
    output = tmp_path / "linear_fragments.gjf"
    write_gicforge_gaussian_input(
        tmp_path / "linear_fragments.xyzin",
        output,
        route="#p hf/sto-3g opt=readallgic",
        g16_compatibility=False,
    )
    assert validate_gaussian_readallgic_input(
        output,
        reference_xyzin=tmp_path / "linear_fragments.xyzin",
    )


def test_singleton_fragment_uses_dimension_aware_special_chart_without_rotation(
    tmp_path: Path,
) -> None:
    source = _write_xyz(
        tmp_path / "dissociative_dihydrogen.xyz",
        """5
nonlinear fragment plus dissociating hydrogen
H 0.000000 0.000000 0.000000
N 0.000000 0.000000 1.000000
C 1.039230 0.000000 1.600000
H 1.543029 0.086824 2.459447
H 0.509268 0.059331 3.068203
""",
    )

    definition = write_sonic_build_sections_from_cartesian(
        source,
        tmp_path / "dissociative_dihydrogen.xyzin",
        fragment_mode="special-coordinates",
    )

    assert definition.fragment_mode == "SPECIAL_COORDINATES"
    assert definition.rank == definition.target_rank == len(definition.gics) == 9
    assert definition.pseudo_bonds == ()
    assert any(primitive.function == "FTRANS" for primitive in definition.primitives)
    assert not any(
        primitive.function == "FROT" and primitive.atoms == (5,)
        for primitive in definition.primitives
    )
    assert all(primitive.function != "L" for primitive in definition.primitives)


def test_transferring_singleton_uses_topology_stable_special_chart(
    tmp_path: Path,
) -> None:
    source = _write_xyz(
        tmp_path / "transferring_singleton_h.xyz",
        """7
transferring singleton hydrogen
C 0.000000 0.000000 0.000000
C 0.000000 0.000000 1.430000
O 1.125833 0.000000 2.080000
H -0.432873 -0.928299 -0.372802
H -0.512132 0.887039 -0.372802
H -0.940376 0.082272 1.975000
H 1.123609 0.101897 0.733853
""",
    )

    definition = write_sonic_build_sections_from_cartesian(
        source,
        tmp_path / "transferring_singleton_h.xyzin",
        fragment_mode="special-coordinates",
    )

    assert definition.fragment_mode == "SPECIAL_COORDINATES"
    assert definition.rank == definition.target_rank == len(definition.gics) == 15
    assert definition.pseudo_bonds == ()
    assert sum(
        primitive.function == "FTRANS" and primitive.atoms == (7,)
        for primitive in definition.primitives
    ) == 2
    assert sum(
        primitive.function == "FC_DIST" and primitive.atoms == (7,)
        for primitive in definition.primitives
    ) == 1
    assert not any(
        primitive.function == "FROT" and primitive.atoms == (7,)
        for primitive in definition.primitives
    )
    assert all(primitive.function != "L" for primitive in definition.primitives)
    assert _normalized_condition(definition) < 12.0


def test_linear_fragment_uses_two_rotation_dimension_special_chart(
    tmp_path: Path,
) -> None:
    source = _write_xyz(
        tmp_path / "near_linear_fragment.xyz",
        """7
nonlinear fragment plus nearly linear triatomic fragment
N 0.00000 0.00000 0.00000
C 0.00000 0.00000 2.00000
O 0.97861 0.00000 2.56500
H 0.97092 0.00000 -0.34382
H -0.93531 0.00000 1.46000
H -0.48546 -0.84084 -0.34382
H -0.48546 0.84084 -0.34382
""",
    )
    target = tmp_path / "near_linear_fragment.xyzin"
    definition = write_sonic_build_sections_from_cartesian(
        source,
        target,
        fragment_mode="special-coordinates",
    )

    assert definition.rank == definition.target_rank == 15
    atlas = read_oracle_coordinate_atlas_contract(target)
    assert {body.dimension for body in atlas.bodies} == {"LINEAR", "NONLINEAR"}
    assert definition.fragment_mode == "SPECIAL_COORDINATES"
    linear_rotations = tuple(
        primitive
        for primitive in definition.primitives
        if primitive.function == "FROT" and len(primitive.frame_atoms) == 1
    )
    assert len(linear_rotations) == 2
    coordinates = np.asarray(definition.reference_coordinates_angstrom, dtype=float)
    analytic = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
    rotation_indices = tuple(
        index for index, gic in enumerate(definition.gics) if gic.family == "FRAG_ORIENTATION"
    )
    numerical = np.zeros((len(rotation_indices), coordinates.size), dtype=float)
    step = 1.0e-6
    for column in range(coordinates.size):
        plus = coordinates.copy().reshape(-1)
        minus = coordinates.copy().reshape(-1)
        plus[column] += step
        minus[column] -= step
        plus_values = evaluate_gic_values(
            definition,
            coordinates_angstrom=plus.reshape(coordinates.shape),
        )
        minus_values = evaluate_gic_values(
            definition,
            coordinates_angstrom=minus.reshape(coordinates.shape),
        )
        numerical[:, column] = (
            plus_values[np.asarray(rotation_indices)]
            - minus_values[np.asarray(rotation_indices)]
        ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic[np.asarray(rotation_indices)],
        numerical,
        atol=2.0e-7,
        rtol=2.0e-6,
    )
    for primitive in linear_rotations:
        sparse = analytic_primitive_second_derivative(
            primitive,
            coordinates,
            reference_coordinates=coordinates,
        )
        second = np.zeros((coordinates.size, coordinates.size), dtype=float)
        for row, column, value in sparse.entries:
            second[row, column] = value
        numerical_second = np.zeros_like(second)
        second_step = 2.0e-5
        for column in range(coordinates.size):
            plus = coordinates.copy().reshape(-1)
            minus = coordinates.copy().reshape(-1)
            plus[column] += second_step
            minus[column] -= second_step
            plus_row = _analytic_b_row(
                primitive,
                plus.reshape(coordinates.shape),
                reference_coords=coordinates,
            )
            minus_row = _analytic_b_row(
                primitive,
                minus.reshape(coordinates.shape),
                reference_coords=coordinates,
            )
            numerical_second[:, column] = (plus_row - minus_row) / (2.0 * second_step)
        np.testing.assert_allclose(second, second.T, atol=2.0e-10)
        np.testing.assert_allclose(second, numerical_second, atol=2.0e-5, rtol=2.0e-5)

    angle = 0.37
    rigid_rotation = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    transformed = coordinates @ rigid_rotation.T + np.asarray([1.7, -0.4, 0.8])
    transformed_values = evaluate_gic_values(definition, coordinates_angstrom=transformed)
    reference_values = evaluate_gic_values(definition)
    primitive_function = {
        primitive.identifier: primitive.function for primitive in definition.primitives
    }
    invariant_indices = tuple(
        index
        for index, gic in enumerate(definition.gics)
        if all(
            primitive_function[primitive_id] != "SOOP"
            for primitive_id, _coefficient in (
                gic.coefficients or ((gic.primitive_id, 1.0),)
            )
        )
    )
    np.testing.assert_allclose(
        transformed_values[np.asarray(invariant_indices)],
        reference_values[np.asarray(invariant_indices)],
        atol=2.0e-8,
        rtol=2.0e-8,
    )

    # The frozen-pole stereographic chart has rank two throughout ordinary
    # reorientations of the linear body.  The previous fixed pair of SO(3)
    # exponential-map components could collapse to rank one away from the
    # reference orientation.
    moving_atoms = np.asarray(linear_rotations[0].atoms, dtype=int) - 1
    moving_center = coordinates[moving_atoms].mean(axis=0)
    for axis_index in range(3):
        axis = np.zeros(3, dtype=float)
        axis[axis_index] = 1.0
        cross = np.asarray(
            [
                [0.0, -axis[2], axis[1]],
                [axis[2], 0.0, -axis[0]],
                [-axis[1], axis[0], 0.0],
            ]
        )
        for rotation_angle in np.linspace(-2.4, 2.4, 17):
            rotation = (
                np.eye(3) * np.cos(rotation_angle)
                + (1.0 - np.cos(rotation_angle)) * np.outer(axis, axis)
                + np.sin(rotation_angle) * cross
            )
            reoriented = coordinates.copy()
            reoriented[moving_atoms] = (
                (coordinates[moving_atoms] - moving_center) @ rotation.T + moving_center
            )
            rows = np.asarray(
                build_gic_b_matrix(
                    definition,
                    coordinates_angstrom=reoriented,
                ).rows,
                dtype=float,
            )
            normalized = rows / np.linalg.norm(rows, axis=1)[:, None]
            singular = np.linalg.svd(normalized, compute_uv=False)
            assert np.linalg.matrix_rank(
                normalized,
                tol=1.0e-8 * singular[0],
            ) == definition.target_rank
            assert singular[-1] > 1.0e-3


def test_open_nonlinear_minimum_uses_only_the_atlas_contact_pose_chart(
    tmp_path: Path,
) -> None:
    source = _write_xyz(
        tmp_path / "water_dimer.xyz",
        """6
water dimer
O 0.00 0.00 0.00
H 0.96 0.00 0.00
H -0.24 0.93 0.00
O 0.00 0.00 3.20
H 0.96 0.00 3.20
H -0.24 0.93 3.20
""",
    )
    automatic = write_sonic_build_sections_from_cartesian(
        source,
        tmp_path / "automatic.xyzin",
    )
    with pytest.raises(GICForgeContractError, match="cannot override"):
        write_sonic_build_sections_from_cartesian(
            source,
            tmp_path / "pseudo.xyzin",
            fragment_mode="pseudo-bonds",
        )

    assert automatic.fragment_mode == "SPECIAL_COORDINATES"
    assert automatic.rank == automatic.target_rank == len(automatic.gics) == 12
    assert automatic.pseudo_bonds == ()
    assert sum(gic.family == "FRAG_TRANSLATION" for gic in automatic.gics) == 2
    assert sum(gic.family == "FRAG_DISTANCE" for gic in automatic.gics) == 1
    assert sum(gic.family == "FRAG_ORIENTATION" for gic in automatic.gics) == 3
