from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
from matrix_fragments import write_fragment_build_section
from matrix_fragments import write_interaction_center_section
from matrix_link import direct_fragment_rigid_prediction, direct_fragment_rigid_tangent
from matrix_smith import (
    CoordinateRegistry,
    FrozenGIC,
    GICDefinition,
    GICPointGroupOperation,
    GICPrimitive,
    SparseBRow,
    build_gic_b_matrix_from_xyzin,
    difference,
    elliptic_quadratic,
    evaluate_coordinate_functions,
    evaluate_gic_values,
    gaussian_gic_lines_from_xyzin,
    polar_radius,
    primitive_signature,
    sum_coordinates,
    symmetrize_gic_definition,
    total_symmetric_gic_names,
    write_gicforge_build_sections,
)


def test_frisch_si_formamide_transfer_coordinates_are_generated_functions() -> None:
    """Gaussian SI-style Sigma/Delta transfer variables without hand-written GIC input."""

    registry = CoordinateRegistry(prefix="SMITH")
    nh = registry.primitive("R", (4, 5), label="formamide_NH_transfer_bond")
    oh = registry.primitive("R", (2, 5), label="formamide_OH_transfer_bond")
    sigma = sum_coordinates(nh.signature, oh.signature)
    delta = difference(nh.signature, oh.signature)
    registry.register(sigma.signature, label="formamide_sigma_transfer", payload=sigma)
    registry.register(delta.signature, label="formamide_delta_transfer", payload=delta)

    nh_row = SparseBRow.from_dense(
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
    )
    oh_row = SparseBRow.from_dense(
        np.array([0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    )
    values = {nh.signature: 1.02, oh.signature: 1.21}
    rows = {nh.signature: nh_row, oh.signature: oh_row}

    all_values, all_rows, _evaluations = evaluate_coordinate_functions((sigma, delta), values, rows)

    assert len(registry) == 4
    assert registry.get(primitive_signature("R", (5, 4))) == nh
    assert all_values[sigma.signature] == pytest.approx(2.23)
    assert all_values[delta.signature] == pytest.approx(-0.19)
    assert np.allclose(all_rows[sigma.signature].to_dense(), nh_row.to_dense() + oh_row.to_dense())
    assert np.allclose(all_rows[delta.signature].to_dense(), nh_row.to_dense() - oh_row.to_dense())


def test_frisch_si_li2_ar_polar_and_elliptic_functions_use_generated_fragment_axes() -> None:
    """Li2--Ar SI polar/elliptic scan variables as functions of generated FTRANS axes."""

    registry = CoordinateRegistry(prefix="SMITH")
    x_axis = registry.primitive("FTRANS", (3,), mode=0, ref_atoms=(1, 2), label="Ar_x")
    y_axis = registry.primitive("FTRANS", (3,), mode=1, ref_atoms=(1, 2), label="Ar_y")
    radius = polar_radius(x_axis.signature, y_axis.signature)
    ellipse = elliptic_quadratic(x_axis.signature, y_axis.signature, a=7.084, b=4.718)
    registry.register(radius.signature, label="Li2Ar_polar_radius", payload=radius)
    registry.register(ellipse.signature, label="Li2Ar_elliptic_constraint", payload=ellipse)

    x_row = SparseBRow.from_dense(np.array([-0.5, 0.0, 0.0, -0.5, 0.0, 0.0, 1.0, 0.0, 0.0]))
    y_row = SparseBRow.from_dense(np.array([0.0, -0.5, 0.0, 0.0, -0.5, 0.0, 0.0, 1.0, 0.0]))
    values = {x_axis.signature: 3.0, y_axis.signature: 4.0}
    rows = {x_axis.signature: x_row, y_axis.signature: y_row}

    all_values, all_rows, _evaluations = evaluate_coordinate_functions(
        (radius, ellipse), values, rows
    )

    assert len(registry) == 4
    assert all_values[radius.signature] == pytest.approx(5.0)
    assert np.allclose(
        all_rows[radius.signature].to_dense(),
        0.6 * x_row.to_dense() + 0.8 * y_row.to_dense(),
    )
    assert all_values[ellipse.signature] == pytest.approx((3.0 / 7.084) ** 2 + (4.0 / 4.718) ** 2)
    assert all_rows[ellipse.signature].nnz == 6


def test_frisch_si_xy3_symmetrized_block_is_constructed_by_projector() -> None:
    """XY3 SI-style symmetric/local combinations are generated from a C3v block."""

    primitives = (
        GICPrimitive("P001", "Bend0001", "BEND", "A", (2, 1, 3)),
        GICPrimitive("P002", "Bend0002", "BEND", "A", (3, 1, 4)),
        GICPrimitive("P003", "Bend0003", "BEND", "A", (4, 1, 2)),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C3v",
        symmetrize=False,
        target_rank=3,
        rank=3,
        candidate_count=3,
        reference_coordinates_angstrom=((0.0, 0.0, 0.0),) * 4,
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{idx:03d}",
                name=primitive.name,
                family=primitive.family,
                irrep="UNASSIGNED",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for idx, primitive in enumerate(primitives, start=1)
        ),
    )
    identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    operations = (
        GICPointGroupOperation("E", identity, (1, 2, 3, 4)),
        GICPointGroupOperation("C3z^1", identity, (1, 3, 4, 2)),
        GICPointGroupOperation("C3z^2", identity, (1, 4, 2, 3)),
        GICPointGroupOperation("sigma_v_3_0", identity, (1, 2, 4, 3)),
        GICPointGroupOperation("sigma_v_3_1", identity, (1, 4, 3, 2)),
        GICPointGroupOperation("sigma_v_3_2", identity, (1, 3, 2, 4)),
    )

    symmetrized = symmetrize_gic_definition(
        definition,
        atom_symbols=("N", "H", "H", "H"),
        symmetry_operations=operations,
    )

    assert symmetrized.symmetry_diagnostics is not None
    assert symmetrized.symmetry_diagnostics.method == "POINT_GROUP_PROJECTOR"
    assert [gic.name for gic in symmetrized.gics] == ["A1Bend001", "EBend001", "EBend002"]
    assert [gic.irrep for gic in symmetrized.gics] == ["A1", "E", "E"]
    assert total_symmetric_gic_names(symmetrized) == ("A1Bend001",)


def test_frisch_si_fragment_rotor_coordinates_are_generated_for_weak_complex(
    tmp_path: Path,
) -> None:
    """Benzene-dimer/water-cluster SI rotor idea as automatic protected fragment rows."""

    source = tmp_path / "water_dimer.xyz"
    source.write_text(
        "\n".join(
            [
                "6",
                "water dimer Frisch-SI rotor proxy",
                "O 0.00 0.00 0.00",
                "H 0.96 0.00 0.00",
                "H -0.24 0.93 0.00",
                "O 0.00 0.00 3.20",
                "H 0.96 0.00 3.20",
                "H -0.24 0.93 3.20",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    xyzin = tmp_path / "water_dimer.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    write_fragment_build_section(xyzin)
    definition = write_gicforge_build_sections(xyzin, fragment_mode="special-coordinates")
    matrix = build_gic_b_matrix_from_xyzin(xyzin)

    families = {gic.family for gic in definition.gics}
    primitive_functions = {primitive.function for primitive in definition.primitives}
    fragment_orientation_rows = [
        row
        for name, row in zip(matrix.coordinate_names, matrix.sparse_rows)
        if name.startswith("FRot")
    ]

    assert definition.fragment_mode == "SPECIAL_COORDINATES"
    assert {"FRAG_DISTANCE", "FRAG_TRANSLATION", "FRAG_ORIENTATION"}.issubset(families)
    assert {"FTRANS", "FROT"}.issubset(primitive_functions)
    assert not any(
        ":FRAG_DISTANCE:" in detail
        for detail in definition.reduction_diagnostics.skipped_dependent_details
    )
    assert fragment_orientation_rows
    assert all(row.nnz > 0 for row in fragment_orientation_rows)
    assert matrix.sparse_matrix().to_dense().shape == (definition.rank, 18)

    values = evaluate_gic_values(definition)
    target = values.copy()
    rigid_indices = [
        index
        for index, gic in enumerate(definition.gics)
        if gic.family in {"FRAG_DISTANCE", "FRAG_TRANSLATION", "FRAG_ORIENTATION"}
    ]
    target[rigid_indices] += np.asarray([0.08, -0.04, 0.03, 0.06, -0.03, 0.04])
    prediction = direct_fragment_rigid_prediction(
        definition,
        definition.reference_coordinates_angstrom,
        target,
        lambda trial: evaluate_gic_values(definition, coordinates_angstrom=trial),
    )
    predicted_values = evaluate_gic_values(
        definition, coordinates_angstrom=prediction.coordinates_angstrom
    )
    assert set(rigid_indices).issubset(prediction.handled_indices)
    assert np.linalg.norm(target[rigid_indices] - predicted_values[rigid_indices]) < 0.02

    tangent = direct_fragment_rigid_tangent(
        definition,
        definition.reference_coordinates_angstrom,
        np.asarray(matrix.rows, dtype=float),
    )
    assert set(rigid_indices) == set(tangent.handled_indices)
    identity_columns = np.asarray(matrix.rows, dtype=float) @ tangent.cartesian_from_q
    assert np.max(
        np.abs(identity_columns[:, rigid_indices] - np.eye(definition.rank)[:, rigid_indices])
    ) < 1.0e-9

    # The differential used to pull back an analytic Cartesian gradient must
    # be the tangent of the same finite SO(3) predictor used for a real step.
    frot_index = next(
        index for index in rigid_indices if definition.gics[index].family == "FRAG_ORIENTATION"
    )
    epsilon = 1.0e-6
    plus = values.copy()
    minus = values.copy()
    plus[frot_index] += epsilon
    minus[frot_index] -= epsilon
    plus_coords = direct_fragment_rigid_prediction(
        definition,
        definition.reference_coordinates_angstrom,
        plus,
        lambda trial: evaluate_gic_values(definition, coordinates_angstrom=trial),
    ).coordinates_angstrom
    minus_coords = direct_fragment_rigid_prediction(
        definition,
        definition.reference_coordinates_angstrom,
        minus,
        lambda trial: evaluate_gic_values(definition, coordinates_angstrom=trial),
    ).coordinates_angstrom
    predictor_tangent = (plus_coords - minus_coords).reshape(-1) / (2.0 * epsilon)
    assert np.max(
        np.abs(predictor_tangent - tangent.cartesian_from_q[:, frot_index])
    ) < 2.0e-5


def test_frisch_si_cyclohexane_puckering_is_generated_without_hand_gic(
    tmp_path: Path,
) -> None:
    """Frisch Figure-9/SI cyclohexane puckering motif without handwritten Gcyc input."""

    source = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "test_molecules"
        / "molecules"
        / "cyclohexane.inp"
    )
    xyzin = tmp_path / "cyclohexane.xyzin"

    preprocess_to_enriched_xyz(source, xyzin)
    write_validation_section(xyzin)
    raw_xyzin = xyzin.read_text(encoding="utf-8")

    assert "#GIC" not in raw_xyzin
    assert "#SMITH_SEMANTIC" not in raw_xyzin

    definition = write_gicforge_build_sections(
        xyzin,
        symmetrize=True,
        ring_puckering_model="local_out_of_plane",
    )
    matrix = build_gic_b_matrix_from_xyzin(xyzin)
    gaussian_lines = gaussian_gic_lines_from_xyzin(xyzin)
    rpck_gics = tuple(gic for gic in definition.gics if gic.family == "RING_PUCKER_COMPONENT")
    rpck_lines = tuple(line for line in gaussian_lines if "RPck" in line)

    assert definition.point_group == "D3d"
    assert definition.rank == definition.target_rank == 48
    assert matrix.sparse_matrix().row_count == 48
    assert [gic.irrep for gic in rpck_gics] == ["Eu", "Eu", "A1g"]
    assert "A1gRPck001" in total_symmetric_gic_names(definition)
    linear_rpck_lines = tuple(
        line
        for line in rpck_lines
        if line.startswith(("A1gRPck", "EuRPck"))
    )
    assert len(linear_rpck_lines) == 3
    assert any(line.startswith("A1gRPck001 =") for line in rpck_lines)
    assert all("Z(" in line for line in linear_rpck_lines)
    assert not any(line.startswith("QPck") for line in gaussian_lines)
    assert not any(line.startswith("PhiP") for line in gaussian_lines)
    assert not any("Gcyc" in line or "Ccyc" in line or "Scn0" in line for line in gaussian_lines)


def test_frisch_si_ferrocene_torsional_scan_keeps_generated_center_contract(
    tmp_path: Path,
) -> None:
    """Ferrocene SI-style rotor scan: SMITH rebuilds the model at each torsion."""

    atoms, reference = _ferrocene_reference_geometry()
    lower_fragment = tuple(index for index, row in enumerate(reference) if row[2] < 0.0)
    scan_degrees = (0.0, 9.0, 18.0, 27.0, 36.0)
    expected_groups = ("D5h", "D5", "D5", "D5", "D5d")
    scan_records: list[tuple[float, str, int, int, int, float]] = []

    for angle_degrees, expected_group in zip(scan_degrees, expected_groups):
        coords = _rotate_atoms_about_z(reference, lower_fragment, angle_degrees)
        source = tmp_path / f"ferrocene_{angle_degrees:04.1f}.xyz"
        xyzin = tmp_path / f"ferrocene_{angle_degrees:04.1f}.xyzin"
        _write_xyz(source, atoms, coords, comment=f"ferrocene torsion {angle_degrees:.1f}")

        preprocess_to_enriched_xyz(source, xyzin)
        write_validation_section(xyzin)
        centers = write_interaction_center_section(xyzin)
        definition = write_gicforge_build_sections(xyzin, symmetrize=False)
        matrix = build_gic_b_matrix_from_xyzin(xyzin)
        rows = np.asarray(matrix.rows, dtype=float)
        singular_values = np.linalg.svd(rows, compute_uv=False)
        ring_centers = tuple(center for center in centers.centers if center.kind == "RING_CENTER")
        center_gics = tuple(gic for gic in definition.gics if gic.family == "CENTER_ATOM_DISTANCE")

        assert definition.point_group == expected_group
        assert definition.target_rank == 57
        assert definition.rank == 57
        assert np.linalg.matrix_rank(rows, tol=1.0e-8) == 57
        assert [center.atoms for center in ring_centers] == [
            (1, 3, 6, 5, 4),
            (7, 8, 9, 10, 11),
        ]
        assert len(center_gics) == 2
        assert matrix.sparse_matrix().row_count == 57
        # This XYZ fixture is only symmetric to about 1e-9 angstrom. Count
        # support at the same 1e-8 resolution used for its rank certificate;
        # retain all smaller derivatives in the runtime sparse representation.
        sparse = matrix.sparse_matrix()
        np.testing.assert_allclose(sparse.to_dense(), rows, atol=1.0e-14, rtol=0.0)
        assert np.count_nonzero(np.abs(rows) > 1.0e-8) / rows.size < 0.35
        scan_records.append(
            (
                angle_degrees,
                definition.point_group,
                definition.rank,
                np.linalg.matrix_rank(rows, tol=1.0e-8),
                matrix.sparse_matrix().nnz,
                float(singular_values[-1]),
            )
        )

    assert [record[1] for record in scan_records] == list(expected_groups)
    assert all(record[2] == record[3] == 57 for record in scan_records)
    assert min(record[5] for record in scan_records) > 1.0e-8


def _ferrocene_reference_geometry() -> tuple[tuple[str, ...], np.ndarray]:
    source = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "test_molecules"
        / "molecules"
        / "ferrocene.inp"
    )
    atoms: list[str] = []
    coords: list[tuple[float, float, float]] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 4 or parts[0] not in {"C", "H", "Fe"}:
            continue
        atoms.append(parts[0])
        coords.append(tuple(float(value) for value in parts[1:]))
    return tuple(atoms), np.asarray(coords, dtype=float)


def _rotate_atoms_about_z(
    coords: np.ndarray,
    atom_indices: tuple[int, ...],
    angle_degrees: float,
) -> np.ndarray:
    angle = np.deg2rad(float(angle_degrees))
    rotation = np.asarray(
        [
            (np.cos(angle), -np.sin(angle), 0.0),
            (np.sin(angle), np.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        ],
        dtype=float,
    )
    rotated = np.array(coords, dtype=float, copy=True)
    rotated[list(atom_indices)] = rotated[list(atom_indices)] @ rotation.T
    return rotated


def _write_xyz(path: Path, atoms: tuple[str, ...], coords: np.ndarray, *, comment: str) -> None:
    lines = [str(len(atoms)), comment]
    lines.extend(f"{atom} {x:.12f} {y:.12f} {z:.12f}" for atom, (x, y, z) in zip(atoms, coords))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
