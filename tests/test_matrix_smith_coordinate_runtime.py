from __future__ import annotations

import numpy as np
import pytest

from matrix_smith import (
    CoordinateRegistry,
    FrozenGIC,
    GICDefinition,
    GICPrimitive,
    SparseBMatrix,
    SparseBRow,
    build_gic_b_matrix,
    build_gic_and_primitive_b_matrices,
    build_primitive_b_matrix,
    cosine,
    difference,
    elliptic_quadratic,
    evaluate_coordinate_functions,
    exponential_distance,
    inverse_distance,
    polar_radius,
    primitive_signature,
)
from matrix_smith.runtime.model import GICDefinition as RuntimeGICDefinition
from matrix_smith.runtime.model import evaluate_gic_definition
from matrix_smith.coordinate_kernel.primitives import Primitive


def test_sparse_b_row_combines_and_round_trips_dense_rows() -> None:
    row = SparseBRow(6, ((4, 2.0), (1, 1.0), (4, -0.5), (0, 0.0)))

    assert row.entries == ((1, 1.0), (4, 1.5))
    assert row.nnz == 2
    assert np.allclose(row.to_dense(), np.array([0.0, 1.0, 0.0, 0.0, 1.5, 0.0]))

    other = SparseBRow.from_dense(np.array([1.0, 0.0, 0.0, 0.0, -1.5, 0.0]))
    combined = SparseBRow.combine((1.0, row), (2.0, other))

    assert np.allclose(combined.to_dense(), np.array([2.0, 1.0, 0.0, 0.0, -1.5, 0.0]))

    matrix = SparseBMatrix.from_dense(np.vstack([row.to_dense(), combined.to_dense()]))
    assert matrix.row_count == 2
    assert matrix.column_count == 6
    assert np.allclose(matrix.to_dense(), np.vstack([row.to_dense(), combined.to_dense()]))


def test_coordinate_registry_interns_semantically_identical_coordinates() -> None:
    registry = CoordinateRegistry(prefix="SMITH")

    r12 = registry.primitive("R", (2, 1))
    r21 = registry.primitive("R", (1, 2))
    a213 = registry.primitive("A", (3, 1, 2))
    a312 = registry.primitive("A", (2, 1, 3))
    inv_a = registry.function("inverse_distance", (r12.signature,), parameters={})
    inv_b = registry.function("inverse_distance", (r21.signature,), parameters={})

    assert r12.identifier == r21.identifier
    assert a213.identifier == a312.identifier
    assert inv_a.identifier == inv_b.identifier
    assert len(registry) == 3
    assert registry.records()[0].signature.text().startswith("PRIMITIVE|R|atoms=1-2")


def test_coordinate_function_layer_uses_sparse_chain_rule() -> None:
    r_sig = primitive_signature("R", (1, 2))
    theta_sig = primitive_signature("A", (2, 1, 3))
    r_row = SparseBRow.from_dense(np.array([1.0, 0.0, 0.0, -1.0, 0.0, 0.0]))
    theta_row = SparseBRow.from_dense(np.array([0.0, 2.0, 0.0, 0.0, -2.0, 0.0]))
    values = {r_sig: 2.0, theta_sig: np.pi / 3.0}
    rows = {r_sig: r_row, theta_sig: theta_row}

    definitions = (
        inverse_distance(r_sig),
        exponential_distance(r_sig, alpha=0.5),
        cosine(theta_sig),
        difference(r_sig, theta_sig),
        polar_radius(r_sig, theta_sig),
        elliptic_quadratic(r_sig, theta_sig, a=2.0, b=3.0),
    )
    all_values, all_rows, evaluations = evaluate_coordinate_functions(definitions, values, rows)

    inv = definitions[0].signature
    exp = definitions[1].signature
    cos = definitions[2].signature
    diff = definitions[3].signature
    polar = definitions[4].signature
    elliptic = definitions[5].signature

    assert all_values[inv] == pytest.approx(0.5)
    assert np.allclose(all_rows[inv].to_dense(), -0.25 * r_row.to_dense())
    assert all_values[exp] == pytest.approx(np.exp(-1.0))
    assert np.allclose(all_rows[exp].to_dense(), -0.5 * np.exp(-1.0) * r_row.to_dense())
    assert all_values[cos] == pytest.approx(0.5)
    assert np.allclose(all_rows[cos].to_dense(), -np.sin(np.pi / 3.0) * theta_row.to_dense())
    assert all_values[diff] == pytest.approx(2.0 - np.pi / 3.0)
    assert np.allclose(all_rows[diff].to_dense(), r_row.to_dense() - theta_row.to_dense())
    assert all_values[polar] == pytest.approx(np.hypot(2.0, np.pi / 3.0))
    assert all_values[elliptic] == pytest.approx((2.0 / 2.0) ** 2 + ((np.pi / 3.0) / 3.0) ** 2)
    assert evaluations[inv].b_row.nnz == 2


def test_gic_b_matrix_carries_sparse_runtime_rows() -> None:
    coords = np.array(
        [
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 1.0, 0.0),
        ],
        dtype=float,
    )
    primitives = (
        GICPrimitive("P001", "R12", "STRETCH", "R", (1, 2)),
        GICPrimitive("P002", "R13", "STRETCH", "R", (1, 3)),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=3,
        rank=2,
        candidate_count=2,
        reference_coordinates_angstrom=tuple(
            tuple(float(value) for value in row) for row in coords
        ),
        primitives=primitives,
        gics=(
            FrozenGIC(
                "GIC001",
                "SStr001",
                "STRETCH",
                "A",
                "P001",
                "R(1,2)+R(1,3)",
                coefficients=(("P001", 1.0 / np.sqrt(2.0)), ("P002", 1.0 / np.sqrt(2.0))),
            ),
        ),
    )

    matrix = build_gic_b_matrix(definition)
    sparse = matrix.sparse_matrix()

    assert len(matrix.sparse_rows) == 1
    assert sparse.row_count == 1
    assert sparse.column_count == 9
    assert sparse.nnz == matrix.sparse_rows[0].nnz
    assert np.allclose(sparse.to_dense(), np.asarray(matrix.rows, dtype=float))
    assert sparse.density < 1.0


def test_paired_b_matrix_evaluation_is_exactly_equivalent() -> None:
    coords = np.array(
        [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)],
        dtype=float,
    )
    primitives = (
        GICPrimitive("P001", "R12", "STRETCH", "R", (1, 2)),
        GICPrimitive("P002", "R13", "STRETCH", "R", (1, 3)),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=1,
        rank=1,
        candidate_count=2,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coords),
        primitives=primitives,
        gics=(
            FrozenGIC(
                "GIC001",
                "SStr001",
                "STRETCH",
                "A",
                "P001",
                "R(1,2)+R(1,3)",
                coefficients=(("P001", 0.5), ("P002", -0.5)),
            ),
        ),
    )

    paired_gic, paired_primitive = build_gic_and_primitive_b_matrices(definition)
    separate_gic = build_gic_b_matrix(definition)
    separate_primitive = build_primitive_b_matrix(definition)

    assert paired_gic == separate_gic
    assert paired_primitive == separate_primitive


def test_runtime_gic_evaluation_keeps_construction_and_sparse_b_evaluation_separate() -> None:
    coords = np.array([(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)], dtype=float)
    definition = RuntimeGICDefinition(
        atom_symbols=("H", "H"),
        atomic_numbers=(1, 1),
        reference_coordinates_angstrom=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        primitives=(Primitive("bond", (0, 1)),),
        u_matrix=np.array([[1.0]], dtype=float),
        labels=("GIC001 bond",),
        names=("RHH",),
        irreps=("A",),
        point_group="C1",
        symmetrized=False,
    )

    evaluation = evaluate_gic_definition(definition, coords)

    assert evaluation.sparse_b_matrix is not None
    assert evaluation.primitive_sparse_b_matrix is not None
    assert np.allclose(evaluation.sparse_b_matrix.to_dense(), evaluation.b_matrix)
    assert np.allclose(
        evaluation.primitive_sparse_b_matrix.to_dense(), evaluation.primitive_b_matrix
    )
