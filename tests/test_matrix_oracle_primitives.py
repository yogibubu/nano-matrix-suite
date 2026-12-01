from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import (
    Primitive,
    PrimitiveFunctionalPolicy,
    PrimitiveTarget,
    RefinementLayer,
    SynthonTypingThresholds,
    ValenceLevel,
    backtransform_primitive_targets,
    build_accuracy_ladder_plan,
    build_l1_refinement_targets,
    build_primitive_contract,
    build_topology_objects,
    core_valence_bond_shift,
    eval_primitives,
    evaluate_primitive_force_field,
    evaluate_cv_exponential_field,
    evaluate_torsion_fourier_parameter,
    derive_primitive_mm_force_field,
    preprocess_to_enriched_xyz,
    primitive_b_matrix,
    primitive_force_field_bonded_cartesian_gradient,
    read_enriched_xyz,
    read_primitive_contract,
    validate_primitive_contract,
    write_validation_section,
)
from matrix_chem.topology.elements import atomic_number
from matrix_chem.primitive_coordinates import (
    compile_local_primitive_plan,
    compiled_local_primitive_values_and_sparse_gradients,
    eval_primitive,
    grad_primitive,
)
from matrix_chem.primitive_force_field import evaluate_primitive_functional_parameter
from matrix_chem.topology.continuous_graph import (
    ContinuousGraph,
    _bond_order_switched,
    bond_order_components,
    connectivity_effective_covalent_radius,
    pauling_bond_order,
)
from matrix_chem.topology.covalent_radii import covalent_radius
from matrix_chem.topology.descriptor_parameters import CNA_ALPHA
from matrix_chem.topology.discrete_graph import DiscreteGraph
from matrix_core import read_sectioned_lines, section_content
from matrix_smith import write_gicforge_build_sections


WATER_ATOMS = (8, 1, 1)
WATER_COORDS = np.asarray(
    [
        [0.000000, 0.000000, 0.000000],
        [0.957200, 0.000000, 0.000000],
        [-0.239987, 0.927297, 0.000000],
    ]
)


def test_compiled_local_primitive_batch_matches_python_reference():
    coordinates = np.asarray(
        [
            [0.1, 0.2, 0.3],
            [1.2, -0.1, 0.4],
            [-0.3, 1.1, -0.2],
            [0.6, 0.7, 1.4],
            [1.8, 0.2, -0.7],
        ]
    )
    primitives = (
        Primitive("bond", (0, 1)),
        Primitive("angle", (0, 1, 2)),
        Primitive("dihedral", (0, 1, 2, 3)),
        Primitive("out_of_plane", (0, 1, 2, 3)),
        Primitive("out_of_plane_height", (0, 1, 2, 3)),
        Primitive("linear_bend", (0, 1, 2), mode=-1),
        Primitive("linear_bend", (0, 1, 2), mode=-2),
        Primitive("linear_bend", (0, 1, 2), mode=-1, ref=(4,)),
        Primitive("linear_bend", (0, 1, 2), mode=-2, ref=(4,)),
    )

    compiled = compiled_local_primitive_values_and_sparse_gradients(
        primitives, coordinates
    )
    if compiled is None:
        pytest.skip("matrix_chem native extension is unavailable")
    values, rows = compiled

    np.testing.assert_allclose(
        values,
        [eval_primitive(primitive, coordinates) for primitive in primitives],
        rtol=0.0,
        atol=2.0e-14,
    )
    for primitive, row in zip(primitives, rows, strict=True):
        dense = np.zeros(coordinates.size)
        for column, value in row:
            dense[column] = value
        np.testing.assert_allclose(
            dense,
            grad_primitive(primitive, coordinates).reshape(-1),
            rtol=0.0,
            atol=2.0e-13,
        )


def test_four_atom_linear_bend_without_separate_reference_is_evaluable():
    coordinates = np.asarray(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.01, -1.0, 0.02], [1.0, 0.0, 1.0]]
    )
    for mode in (-1, -2):
        four_atom = Primitive("linear_bend", (0, 1, 2, 3), mode=mode)
        referenced = Primitive("linear_bend", (0, 1, 2), mode=mode, ref=(3,))
        assert eval_primitive(four_atom, coordinates) == pytest.approx(
            eval_primitive(referenced, coordinates), abs=1.0e-14
        )
        np.testing.assert_allclose(
            grad_primitive(four_atom, coordinates),
            grad_primitive(referenced, coordinates),
            rtol=0.0,
            atol=1.0e-13,
        )


def test_primitive_contract_accepts_equivalent_dihedral_branch():
    from matrix_chem.primitive_coordinates import PrimitiveCoordinateContract

    coordinates = np.asarray(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]
    )
    contract = PrimitiveCoordinateContract(
        schema="matrix.xyz.primitives.v2",
        primitives=(Primitive("dihedral", (0, 1, 2, 3)),),
        reference_values=(-np.pi,),
        reference_geometry_sha256="",
        b_matrix_sha256="",
        b_matrix_rank=0,
        b_matrix_columns=12,
    )
    validate_primitive_contract(contract, coordinates)


def test_compiled_local_gic_values_include_periodic_phase_and_combination():
    from matrix_chem import _chem_native

    if not hasattr(_chem_native, "local_gic_values"):
        pytest.skip("matrix_chem native GIC value kernel is unavailable")
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 1.0, 0.0], [2.0, 1.0, -0.2]]
    )
    primitives = (Primitive("bond", (0, 1)), Primitive("dihedral", (0, 1, 2, 3)))
    plan = compile_local_primitive_plan(primitives)
    assert plan is not None
    raw = np.asarray([eval_primitive(item, coordinates) for item in primitives])
    reference = np.asarray([raw[0], raw[1] + 2.0 * np.pi])
    combination_data = np.asarray([1.0, 0.5, 1.0])
    combination_indices = np.asarray([0, 0, 1], dtype=np.intp)
    combination_indptr = np.asarray([0, 1, 3], dtype=np.intp)
    empty_i = np.asarray([], dtype=np.intp)
    empty_f = np.asarray([], dtype=float)
    result = _chem_native.local_gic_values(
        coordinates,
        plan.kinds,
        plan.atoms,
        plan.counts,
        plan.modes,
        reference,
        combination_data,
        combination_indices,
        combination_indptr,
        np.asarray([1], dtype=np.intp),
        empty_i,
        empty_i,
        empty_i,
        empty_f,
        empty_f,
        empty_f,
        empty_i,
        empty_f,
        empty_f,
    )
    expected_dihedral = raw[1] + 2.0 * np.pi
    np.testing.assert_allclose(
        result,
        np.asarray([raw[0], 0.5 * raw[0] + expected_dihedral]),
        rtol=0.0,
        atol=2.0e-14,
    )


def test_oracle_fast_preperception_preserves_complete_continuous_state():
    numbers = np.asarray((6, 6, 8, 1, 1, 1, 1))
    coordinates = np.asarray(
        [
            [0.00, 0.00, 0.00],
            [1.42, 0.00, 0.00],
            [2.65, 0.25, 0.00],
            [-0.55, 0.90, 0.00],
            [-0.55, -0.90, 0.00],
            [1.55, -1.00, 0.00],
            [3.20, -0.55, 0.00],
        ]
    )
    original_coordinates = coordinates.copy()
    graph = ContinuousGraph(coordinates, numbers)
    discrete = DiscreteGraph(graph)

    assert graph._CONNECTIVITY is None
    assert graph._BO is None
    assert graph._pair_distances is None
    assert discrete.bonds
    coordinates[0, 0] = 100.0
    np.testing.assert_array_equal(graph.coords, original_coordinates)

    reference_coordination = np.zeros(len(numbers))
    for left, right in graph.candidate_pairs:
        radius_left = covalent_radius(int(numbers[left]))
        radius_right = covalent_radius(int(numbers[right]))
        if radius_left is None or radius_right is None:
            continue
        distance = float(
            np.linalg.norm(
                original_coordinates[left] - original_coordinates[right]
            )
        )
        contribution = 0.5 * (
            1.0
            + math.erf(
                CNA_ALPHA
                * (radius_left + radius_right - distance)
            )
        )
        reference_coordination[left] += contribution
        reference_coordination[right] += contribution
    np.testing.assert_allclose(
        graph.coordination_numbers,
        reference_coordination,
        rtol=0.0,
        atol=4.0e-15,
    )

    expected_connectivity = np.zeros((len(numbers), len(numbers)))
    expected_order = np.zeros_like(expected_connectivity)
    expected_sigma = np.zeros_like(expected_connectivity)
    expected_pi = np.zeros_like(expected_connectivity)
    expected_pi_pi = np.zeros_like(expected_connectivity)
    effective_radii = tuple(
        connectivity_effective_covalent_radius(number, coordination)
        for number, coordination in zip(
            numbers,
            reference_coordination,
            strict=True,
        )
    )
    for left, right in graph.candidate_pairs:
        distance = graph.pair_distances[(left, right)]
        connectivity = _bond_order_switched(
            distance,
            effective_radii[left] + effective_radii[right],
        )
        order = pauling_bond_order(
            left,
            right,
            numbers,
            original_coordinates,
            distance=distance,
        )
        components = bond_order_components(order)
        for matrix, value in (
            (expected_connectivity, connectivity),
            (expected_order, order),
            (expected_sigma, components.sigma),
            (expected_pi, components.pi),
            (expected_pi_pi, components.pi_pi),
        ):
            matrix[left, right] = matrix[right, left] = value

    np.testing.assert_allclose(graph.CONNECTIVITY, expected_connectivity, atol=2.0e-15)
    np.testing.assert_allclose(graph.BO, expected_order, atol=2.0e-15)
    np.testing.assert_allclose(graph.BO_SIGMA, expected_sigma, atol=2.0e-15)
    np.testing.assert_allclose(graph.BO_PI, expected_pi, atol=2.0e-15)
    np.testing.assert_allclose(graph.BO_PI_PI, expected_pi_pi, atol=2.0e-15)


def test_oracle_large_chain_keeps_topology_and_primitive_wilson_storage_sparse():
    atom_count = 300
    coordinates = np.zeros((atom_count, 3), dtype=float)
    coordinates[:, 0] = 1.42 * np.arange(atom_count)
    coordinates[:, 1] = 0.2 * (np.arange(atom_count) % 2)
    numbers = np.full(atom_count, 6, dtype=int)

    continuous, discrete, _rings, _synthons, _aromaticity = build_topology_objects(
        coordinates,
        numbers,
    )
    contract = build_primitive_contract(discrete, coordinates)

    assert continuous.pair_screening_backend == "spatial-regions-cpu"
    assert continuous._CONNECTIVITY is None
    assert continuous._BO is None
    assert contract.b_matrix_storage == "CSR_LOCAL"
    assert (
        contract.b_matrix_rank_method
        == "STRUCTURAL_BIPARTITE_MATCHING_RIGID_GAUGE_CEILING"
    )
    assert contract.b_matrix_columns == 3 * atom_count


def test_oracle_linear_bend_analytic_rows_match_coordinate_finite_differences():
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.001, 0.002]], dtype=float
    )
    primitives = (
        Primitive("linear_bend", (0, 1, 2), mode=-1),
        Primitive("linear_bend", (0, 1, 2), mode=-2),
    )
    analytic = primitive_b_matrix(primitives, coordinates)
    numerical = np.zeros_like(analytic)
    step = 1.0e-6
    for column in range(coordinates.size):
        plus = coordinates.reshape(-1).copy()
        minus = coordinates.reshape(-1).copy()
        plus[column] += step
        minus[column] -= step
        numerical[:, column] = (
            eval_primitives(primitives, plus.reshape(coordinates.shape))
            - eval_primitives(primitives, minus.reshape(coordinates.shape))
        ) / (2.0 * step)

    np.testing.assert_allclose(analytic, numerical, atol=2.0e-9)


def test_oracle_referenced_linear_bends_match_gaussian_four_atom_rows():
    coordinates = np.asarray(
        [
            [1.48748492, 0.49111934, 0.0],
            [1.15178093, -0.62968520, 0.0],
            [-1.08503840, 0.04028814, 0.0],
            [0.82841478, -1.70929779, 0.0],
        ],
        dtype=float,
    )
    primitives = (
        Primitive("linear_bend", (0, 1, 3), mode=-1, ref=(2,)),
        Primitive("linear_bend", (0, 1, 3), mode=-2, ref=(2,)),
    )

    assert tuple(primitive.label for primitive in primitives) == (
        "L(1,2,4,3,-1)",
        "L(1,2,4,3,-2)",
    )
    np.testing.assert_allclose(eval_primitives(primitives, coordinates), np.pi, atol=2.0e-8)

    perpendicular_values = []
    for sign in (1.0, -1.0):
        displaced = coordinates.copy()
        displaced[0, 2] += sign * 1.0e-6
        perpendicular_values.append(eval_primitives(primitives, displaced)[1])
    assert max(abs(value - np.pi) for value in perpendicular_values) < 2.0e-6
    assert (perpendicular_values[0] - np.pi) == pytest.approx(
        -(perpendicular_values[1] - np.pi), abs=1.0e-12
    )

    analytic = primitive_b_matrix(primitives, coordinates)
    numerical = np.zeros_like(analytic)
    step = 1.0e-6
    for column in range(coordinates.size):
        plus = coordinates.reshape(-1).copy()
        minus = coordinates.reshape(-1).copy()
        plus[column] += step
        minus[column] -= step
        delta = (
            eval_primitives(primitives, plus.reshape(coordinates.shape))
            - eval_primitives(primitives, minus.reshape(coordinates.shape))
        )
        delta = (delta + np.pi) % (2.0 * np.pi) - np.pi
        numerical[:, column] = delta / (2.0 * step)

    assert np.linalg.matrix_rank(analytic, tol=1.0e-10) == 2
    np.testing.assert_allclose(analytic, numerical, atol=3.0e-9)


def test_oracle_u_and_h_follow_gaussian_argument_order_sign_and_derivatives():
    coordinates = np.asarray(
        [
            [0.10, -0.20, 0.30],
            [1.25, 0.05, 0.20],
            [-0.15, 1.10, 0.45],
            [0.20, -0.35, 1.40],
        ],
        dtype=float,
    )
    primitives = (
        Primitive("out_of_plane", (0, 1, 2, 3)),
        Primitive("out_of_plane_height", (0, 1, 2, 3)),
    )
    center, plane1, plane2, out = coordinates
    vector = out - center
    normal = np.cross(plane1 - center, plane2 - center)
    unit_normal = normal / np.linalg.norm(normal)
    cosine_alpha = float(np.dot(vector / np.linalg.norm(vector), unit_normal))
    expected_u = float(np.arccos(np.clip(cosine_alpha, -1.0, 1.0)) - np.pi / 2.0)
    expected_h = float(np.dot(vector, unit_normal))
    values = eval_primitives(primitives, coordinates)

    np.testing.assert_allclose(values, (expected_u, expected_h), atol=2.0e-15)
    assert values[1] == pytest.approx(-np.linalg.norm(vector) * np.sin(values[0]), abs=2.0e-15)

    analytic = primitive_b_matrix(primitives, coordinates)
    numerical = np.zeros_like(analytic)
    step = 1.0e-6
    for column in range(coordinates.size):
        plus = coordinates.reshape(-1).copy()
        minus = coordinates.reshape(-1).copy()
        plus[column] += step
        minus[column] -= step
        numerical[:, column] = (
            eval_primitives(primitives, plus.reshape(coordinates.shape))
            - eval_primitives(primitives, minus.reshape(coordinates.shape))
        ) / (2.0 * step)
    np.testing.assert_allclose(analytic, numerical, atol=3.0e-10)

    reversed_values = eval_primitives(
        (
            Primitive("out_of_plane", (0, 2, 1, 3)),
            Primitive("out_of_plane_height", (0, 2, 1, 3)),
        ),
        coordinates,
    )
    np.testing.assert_allclose(reversed_values, -values, atol=2.0e-15)


def test_gaussian_h_and_scaled_u_have_the_same_planar_tangent_row():
    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.0, 0.0],
            [0.0, 1.2, 0.0],
            [-0.7, -0.4, 0.0],
        ],
        dtype=float,
    )
    primitives = (
        Primitive("out_of_plane", (0, 1, 2, 3)),
        Primitive("out_of_plane_height", (0, 1, 2, 3)),
    )
    rows = primitive_b_matrix(primitives, coordinates)
    lever = float(np.linalg.norm(coordinates[3] - coordinates[0]))
    np.testing.assert_allclose(rows[1], -lever * rows[0], atol=2.0e-14)
PUBLICATION_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "publication"


@pytest.mark.parametrize(
    ("filename", "formula", "point_group", "bond_count", "ring_count", "aromatic_count"),
    (
        ("pagodane.xyz", {"C": 20, "H": 20}, "D2h", 50, 11, 0),
        ("indane.xyz", {"C": 9, "H": 10}, "Cs", 20, 2, 6),
        ("saccharin.xyz", {"C": 7, "H": 5, "N": 1, "O": 3, "S": 1}, "Cs", 18, 2, 6),
    ),
)
def test_oracle_publication_polycycles_freeze_topology_and_pic_contract(
    tmp_path,
    filename,
    formula,
    point_group,
    bond_count,
    ring_count,
    aromatic_count,
):
    source = PUBLICATION_FIXTURES / filename
    target = tmp_path / f"{source.stem}.xyzin"
    preprocess_to_enriched_xyz(source, target)
    geometry = read_enriched_xyz(target)
    contract = read_primitive_contract(target)
    numbers = tuple(atomic_number(atom) for atom in geometry.atoms)
    _continuous, discrete, rings, _synthons, aromaticity = build_topology_objects(
        geometry.coordinates_angstrom,
        numbers,
    )

    assert {element: geometry.atoms.count(element) for element in formula} == formula
    assert sum(len(neighbors) for neighbors in discrete.adjacency) // 2 == bond_count
    assert len(rings.rings) == ring_count
    assert len(aromaticity.aromatic_atoms) == aromatic_count
    assert contract.b_matrix_rank == 3 * geometry.natoms - 6
    validate_primitive_contract(contract, geometry.coordinates_angstrom)
    from matrix_chem import read_molecular_symmetry

    assert read_molecular_symmetry(target).point_group == point_group


def _water_contract(coords: np.ndarray = WATER_COORDS):
    _continuous, discrete, _rings, _synthons, _aromaticity = build_topology_objects(
        coords, WATER_ATOMS
    )
    return build_primitive_contract(discrete, coords)


def test_oracle_preprocess_freezes_primitive_and_b_contract(tmp_path):
    source = tmp_path / "water.xyz"
    source.write_text(
        "3\nwater\nO 0 0 0\nH 0.9572 0 0\nH -0.239987 0.927297 0\n",
        encoding="utf-8",
    )
    target = tmp_path / "water.xyzin"
    preprocess_to_enriched_xyz(source, target)
    geometry = read_enriched_xyz(target)
    contract = read_primitive_contract(target)
    validate_primitive_contract(contract, geometry.coordinates_angstrom)
    assert contract.schema == "matrix.xyz.primitives.v2"
    assert len(contract.primitives) == 3
    assert contract.b_matrix_rank == 3

    write_validation_section(target)
    definition = write_gicforge_build_sections(target)
    assert definition.primitive_source == "ORACLE_CONTRACT"
    assert definition.primitive_source_schema == contract.schema
    assert definition.primitive_b_matrix_sha256 == contract.b_matrix_sha256
    gic = section_content(read_sectioned_lines(target), "GIC")
    assert "PRIMITIVE_SOURCE ORACLE_CONTRACT" in gic
    assert any("PRIMITIVES=matrix.xyz.primitives.v2" in line for line in gic)


def test_oracle_primitive_values_and_b_are_orientation_covariant():
    contract = _water_contract()
    theta = np.deg2rad(37.0)
    rotation = np.asarray(
        [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]]
    )
    rotated = WATER_COORDS @ rotation.T
    assert np.allclose(
        eval_primitives(contract.primitives, WATER_COORDS),
        eval_primitives(contract.primitives, rotated),
        atol=1.0e-11,
    )
    original_b = primitive_b_matrix(contract.primitives, WATER_COORDS)
    rotated_b = primitive_b_matrix(contract.primitives, rotated)
    cartesian_rotation = np.kron(np.eye(3), rotation)
    assert np.allclose(rotated_b, original_b @ cartesian_rotation.T, atol=2.0e-8)


def test_accuracy_ladder_keeps_cv_transversal_and_l1_refinements_at_l1():
    contract = _water_contract()
    for level in ValenceLevel:
        plan = build_accuracy_ladder_plan(
            contract.primitives,
            WATER_ATOMS,
            valence_level=level,
        )
        assert plan.targets
        assert {target.layer for target in plan.targets} == {RefinementLayer.CORE_VALENCE}
    assert core_valence_bond_shift(8, 1) == pytest.approx(-0.000700422992478)

    l1 = PrimitiveTarget(0, -0.01, RefinementLayer.BL1_CONJUGATION, "test")
    plan = build_accuracy_ladder_plan(
        contract.primitives, WATER_ATOMS, valence_level=ValenceLevel.L1, l1_targets=(l1,)
    )
    assert plan.targets[-1] == l1
    with pytest.raises(ValueError, match="L1 refinement"):
        build_accuracy_ladder_plan(
            contract.primitives,
            WATER_ATOMS,
            valence_level=ValenceLevel.L2,
            l1_targets=(l1,),
        )


def test_bl1_conjugation_domain_includes_aromatic_carbon_bonds(tmp_path):
    from matrix_oracle import analyze_structure

    source = tmp_path / "benzene.xyzin"
    example = (
        Path(__file__).parents[1]
        / "packages/matrix-oracle/src/matrix_oracle/data/examples/benzene.xyz"
    )
    analyze_structure(example, source)
    geometry = read_enriched_xyz(source)
    contract = read_primitive_contract(source)
    numbers = tuple(6 if atom == "C" else 1 for atom in geometry.atoms)
    _continuous, _discrete, _rings, synthons, _aromaticity = build_topology_objects(
        geometry.coordinates_angstrom, numbers
    )
    plan = build_accuracy_ladder_plan(
        contract.primitives,
        numbers,
        valence_level=ValenceLevel.L1,
        include_core_valence=False,
        coordinates_angstrom=geometry.coordinates_angstrom,
        synthons=synthons,
        include_bl1_conjugation=True,
    )

    aromatic_targets = [
        target
        for target in plan.targets
        if target.source == "JCP_IS1_COVALENT_GAUSSIAN_CONJUGATION"
    ]
    assert len(aromatic_targets) == 6


def test_bl1_provisional_polar_sulfur_residual_uses_one_shared_amplitude(tmp_path):
    from matrix_oracle import analyze_structure

    source = tmp_path / "saccharin.xyzin"
    example = (
        Path(__file__).parents[1]
        / "packages/matrix-oracle/src/matrix_oracle/data/examples/saccharin.xyz"
    )
    analyze_structure(example, source)
    geometry = read_enriched_xyz(source)
    contract = read_primitive_contract(source)
    numbers = tuple(atomic_number(atom) for atom in geometry.atoms)
    _continuous, _discrete, _rings, synthons, _aromaticity = build_topology_objects(
        geometry.coordinates_angstrom, numbers
    )
    plan = build_accuracy_ladder_plan(
        contract.primitives,
        numbers,
        valence_level=ValenceLevel.L1,
        include_core_valence=False,
        coordinates_angstrom=geometry.coordinates_angstrom,
        synthons=synthons,
        include_bl1_conjugation=True,
    )
    sulfur_targets = [
        target
        for target in plan.targets
        if target.source == "ORACLE_PROVISIONAL_POLAR_SULFUR_RESIDUAL"
    ]

    assert len(sulfur_targets) == 3
    assert {target.delta for target in sulfur_targets} == {-0.003310}
    sulfur_pairs = {
        tuple(sorted(numbers[atom] for atom in contract.primitives[target.primitive_index].atoms))
        for target in sulfur_targets
    }
    assert sulfur_pairs == {(7, 16), (8, 16)}

    ch_targets = [
        target for target in plan.targets if target.source == "ORACLE_DPCS3_CH_COMPENSATION"
    ]
    assert len(ch_targets) == 4
    assert {target.delta for target in ch_targets} == {-0.000870}


def test_oracle_backtransform_and_redundant_primitive_force_field():
    contract = _water_contract()
    initial = WATER_COORDS.copy()
    values = eval_primitives(contract.primitives, initial)
    targets = {0: float(values[0] - 0.01), 1: float(values[1] - 0.01)}
    result = backtransform_primitive_targets(contract.primitives, initial, targets)
    assert result.converged
    final_values = eval_primitives(contract.primitives, result.coordinates_angstrom)
    assert final_values[0] == pytest.approx(targets[0], abs=1.0e-8)
    assert final_values[1] == pytest.approx(targets[1], abs=1.0e-8)

    force_field = evaluate_primitive_force_field(
        contract.primitives,
        initial,
        values,
        np.ones(len(contract.primitives)),
    )
    assert force_field.energy == pytest.approx(0.0, abs=1.0e-14)
    assert np.allclose(force_field.cartesian_gradient, 0.0)
    assert force_field.cartesian_hessian.shape == (9, 9)


def test_cv_exponential_field_gradient_and_hessian_match_finite_differences():
    numbers = (6, 8)
    coords = np.asarray([[0.0, 0.0, 0.0], [1.30, 0.2, -0.1]])
    analytic = evaluate_cv_exponential_field(numbers, coords, ((0, 1),))
    step_bohr = 2.0e-5
    step_angstrom = step_bohr * 0.529177210903
    numeric_gradient = np.zeros(6)
    numeric_hessian = np.zeros((6, 6))
    for column in range(6):
        plus = coords.copy().reshape(-1)
        minus = coords.copy().reshape(-1)
        plus[column] += step_angstrom
        minus[column] -= step_angstrom
        plus_field = evaluate_cv_exponential_field(numbers, plus.reshape(2, 3), ((0, 1),))
        minus_field = evaluate_cv_exponential_field(numbers, minus.reshape(2, 3), ((0, 1),))
        numeric_gradient[column] = (plus_field.energy_hartree - minus_field.energy_hartree) / (
            2.0 * step_bohr
        )
        numeric_hessian[:, column] = (
            plus_field.gradient_hartree_per_bohr - minus_field.gradient_hartree_per_bohr
        ) / (2.0 * step_bohr)
    np.testing.assert_allclose(analytic.gradient_hartree_per_bohr, numeric_gradient, atol=2.0e-10)
    np.testing.assert_allclose(analytic.hessian_hartree_per_bohr2, numeric_hessian, atol=2.0e-9)


def test_cv_exponential_field_fails_closed_for_unparametrized_elements():
    with pytest.raises(ValueError, match=r"atomic number\(s\): 3"):
        evaluate_cv_exponential_field(
            (3, 1),
            np.asarray([[0.0, 0.0, 0.0], [1.6, 0.0, 0.0]]),
            ((0, 1),),
        )


def test_oracle_perceives_interfragment_hbond_and_builds_calibrated_pl1_target():
    numbers = (8, 1, 1, 8, 1, 1)
    coords = np.asarray(
        [
            [0.00, 0.00, 0.00],
            [0.96, 0.00, 0.00],
            [-0.24, 0.93, 0.00],
            [2.80, 0.00, 0.00],
            [3.76, 0.00, 0.00],
            [2.56, 0.93, 0.00],
        ]
    )
    _continuous, discrete, _rings, synthons, _aromaticity = build_topology_objects(coords, numbers)
    contract = build_primitive_contract(discrete, coords)
    hbonds = [item for item in contract.primitives if item.kind == "hbond_dist"]
    assert any(set(item.atoms) == {1, 3} for item in hbonds)
    targets = build_l1_refinement_targets(
        contract.primitives,
        numbers,
        coords,
        synthons,
        include_conjugation=False,
        include_hydrogen_bonds=True,
    )
    selected = [item for item in targets if item.layer is RefinementLayer.PL1_SELECTED_PAIR]
    assert len(selected) == 1
    assert selected[0].delta > 0.02


def test_cartesian_hessian_yields_typed_pic_force_field():
    contract = _water_contract()
    b_matrix = primitive_b_matrix(contract.primitives, WATER_COORDS)
    reference_constants = np.asarray([1.2, 1.2, 0.4])
    cartesian_hessian = b_matrix.T @ (reference_constants[:, None] * b_matrix)
    _continuous, _discrete, _rings, synthons, _aromaticity = build_topology_objects(
        WATER_COORDS, WATER_ATOMS
    )
    field = derive_primitive_mm_force_field(
        contract.primitives,
        WATER_COORDS,
        cartesian_hessian,
        WATER_ATOMS,
        hessian_unit="hartree/angstrom^2",
        synthons=synthons,
    )
    np.testing.assert_allclose(field.diagonal_force_constants, reference_constants, atol=1.0e-10)
    assert len(field.atomic_types) == 2
    assert field.typed_force_constants[0] == pytest.approx(field.typed_force_constants[1])
    assert field.cartesian_reconstruction_rms < 1.0e-10


def test_oracle_projects_qm_and_correction_separately_into_redundant_pic():
    contract = _water_contract()
    b_matrix = primitive_b_matrix(contract.primitives, WATER_COORDS)
    reference_constants = np.asarray([1.2, 1.2, 0.4])
    correction_constants = np.asarray([0.15, 0.05, 0.02])
    bonded_hessian = b_matrix.T @ (reference_constants[:, None] * b_matrix)
    correction_hessian = b_matrix.T @ (correction_constants[:, None] * b_matrix)

    field = derive_primitive_mm_force_field(
        contract.primitives,
        WATER_COORDS,
        bonded_hessian + correction_hessian,
        WATER_ATOMS,
        hessian_unit="hartree/angstrom^2",
        cartesian_hessian_correction=correction_hessian,
    )

    np.testing.assert_allclose(field.diagonal_force_constants, reference_constants, atol=1.0e-10)
    assert field.cartesian_reconstruction_rms < 1.0e-10


def test_pic_force_field_refits_typed_q0_to_cancel_nonbonded_gradient():
    contract = _water_contract()
    b_matrix = primitive_b_matrix(contract.primitives, WATER_COORDS)
    force_constants = np.asarray([1.2, 1.2, 0.4])
    cartesian_hessian = b_matrix.T @ (force_constants[:, None] * b_matrix)
    reference_values = eval_primitives(contract.primitives, WATER_COORDS)
    target_q0 = np.asarray(
        [
            np.mean(reference_values[:2]) - 0.01,
            np.mean(reference_values[:2]) - 0.01,
            reference_values[2] - 0.02,
        ]
    )
    primitive_shift = reference_values - target_q0
    nonbonded_gradient_angstrom = -(b_matrix.T @ (force_constants * primitive_shift))

    field = derive_primitive_mm_force_field(
        contract.primitives,
        WATER_COORDS,
        cartesian_hessian,
        WATER_ATOMS,
        hessian_unit="hartree/angstrom^2",
        cartesian_gradient_correction=nonbonded_gradient_angstrom * 0.529177210903,
    )

    np.testing.assert_allclose(field.typed_equilibrium_values[:2], target_q0[:2], atol=1.0e-9)
    angle_function = next(item for item in field.functional_parameters if item.kind == "angle")
    assert field.typed_equilibrium_values[2] == pytest.approx(
        dict(angle_function.parameters)["THETA0"], abs=1.0e-12
    )
    assert field.typed_equilibrium_values[2] != pytest.approx(target_q0[2], abs=1.0e-6)
    assert field.primitive_type_ids[0] == field.primitive_type_ids[1]
    assert field.equilibrium_gradient_rms < 1.0e-10
    assert field.equilibrium_gradient_max < 1.0e-9


def test_pic_equilibrium_refit_uses_retained_couplings_and_runtime_centers():
    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.9, 0.2, 0.0]])
    primitives = (Primitive("bond", (0, 1)), Primitive("bond", (1, 2)))
    b_matrix = primitive_b_matrix(primitives, coordinates)
    primitive_hessian = np.asarray([[1.2, 0.35], [0.35, 0.9]])
    required_bonded_gradient = np.asarray([0.04, -0.02])
    nonbonded_gradient_angstrom = -(b_matrix.T @ required_bonded_gradient)

    field = derive_primitive_mm_force_field(
        primitives,
        coordinates,
        b_matrix.T @ primitive_hessian @ b_matrix,
        (6, 6, 8),
        hessian_unit="hartree/angstrom^2",
        cartesian_gradient_correction=nonbonded_gradient_angstrom * 0.529177210903,
        thresholds=SynthonTypingThresholds(
            coupling_relative=0.0,
            coupling_absolute=0.0,
        ),
    )
    bonded_gradient = primitive_force_field_bonded_cartesian_gradient(
        field,
        primitives,
        coordinates,
    )

    assert field.retained_couplings
    np.testing.assert_allclose(
        bonded_gradient + nonbonded_gradient_angstrom,
        0.0,
        atol=1.0e-10,
    )
    assert field.equilibrium_fit_status == "PASS"


def test_atomic_types_require_compatible_hessian_fingerprints():
    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.9, 0.0, 0.0]])
    primitives = (Primitive("bond", (0, 1)), Primitive("bond", (1, 2)))
    b_matrix = primitive_b_matrix(primitives, coordinates)
    primitive_hessian = np.diag([1.0, 2.0])
    cartesian_hessian = b_matrix.T @ primitive_hessian @ b_matrix

    strict = derive_primitive_mm_force_field(
        primitives,
        coordinates,
        cartesian_hessian,
        (6, 6, 6),
        hessian_unit="hartree/angstrom^2",
    )
    loose = derive_primitive_mm_force_field(
        primitives,
        coordinates,
        cartesian_hessian,
        (6, 6, 6),
        hessian_unit="hartree/angstrom^2",
        thresholds=SynthonTypingThresholds(hessian_relative=2.0),
    )

    assert len(strict.atomic_types) == 3
    assert len(loose.atomic_types) == 2


def test_equilibrium_refit_splits_only_an_incompatible_parameter_type():
    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.82, 0.0, 0.0]])
    primitives = (Primitive("bond", (0, 1)), Primitive("bond", (1, 2)))
    b_matrix = primitive_b_matrix(primitives, coordinates)
    primitive_hessian = np.eye(2)
    required_bonded_gradient = np.asarray([0.01, 0.06])
    nonbonded_gradient_angstrom = -(b_matrix.T @ required_bonded_gradient)

    field = derive_primitive_mm_force_field(
        primitives,
        coordinates,
        b_matrix.T @ primitive_hessian @ b_matrix,
        (6, 6, 6),
        hessian_unit="hartree/angstrom^2",
        cartesian_gradient_correction=nonbonded_gradient_angstrom * 0.529177210903,
    )

    assert field.equilibrium_fit_status == "PASS"
    assert field.equilibrium_type_split_count == 1
    assert field.primitive_type_ids[0] != field.primitive_type_ids[1]
    np.testing.assert_allclose(
        field.equilibrium_values - field.typed_equilibrium_values,
        required_bonded_gradient,
        atol=1.0e-10,
    )


def test_pic_force_field_retains_only_local_couplings_and_flags_coupled_torsions():
    coordinates = np.asarray(
        [
            [-0.77, 0.0, 0.0],
            [0.77, 0.0, 0.0],
            [-1.17, 1.0, 0.0],
            [-1.17, -0.5, 0.866],
            [-1.17, -0.5, -0.866],
            [1.17, -1.0, 0.0],
            [1.17, 0.5, 0.866],
            [1.17, 0.5, -0.866],
        ]
    )
    primitives = tuple(
        [Primitive("bond", (0, 1))]
        + [Primitive("bond", (0, atom)) for atom in (2, 3, 4)]
        + [Primitive("bond", (1, atom)) for atom in (5, 6, 7)]
        + [
            Primitive("angle", (2, 0, 1)),
            Primitive("angle", (0, 1, 5)),
            Primitive("dihedral", (2, 0, 1, 5)),
            Primitive("dihedral", (3, 0, 1, 6)),
        ]
    )
    b_matrix = primitive_b_matrix(primitives, coordinates)
    primitive_hessian = np.diag([1.2] + [1.0] * 6 + [0.4, 0.4, 0.2, 0.25])
    primitive_hessian[0, 1] = primitive_hessian[1, 0] = 0.12
    primitive_hessian[7, 9] = primitive_hessian[9, 7] = 0.08
    primitive_hessian[9, 10] = primitive_hessian[10, 9] = 0.08

    field = derive_primitive_mm_force_field(
        primitives,
        coordinates,
        b_matrix.T @ primitive_hessian @ b_matrix,
        (6, 6, 1, 1, 1, 1, 1, 1),
        hessian_unit="hartree/angstrom^2",
    )

    retained = {(item.primitive_indices, item.relation) for item in field.retained_couplings}
    assert ((0, 1), "GEMINAL_BOND_BOND") in retained
    assert ((7, 9), "CONTIGUOUS_ANGLE_TORSION") in retained
    assert len(field.coupling_alerts) == 1
    alert = field.coupling_alerts[0]
    assert alert.primitive_indices == (9, 10)
    assert alert.diagnostic == "REVIEW_2D_FOURIER_TORSION_POTENTIAL"
    assert field.sparse_typed_hessian[9, 10] == 0.0
    assert {item.periodicities for item in field.torsion_fourier_parameters} <= {
        (2, 3),
        (3,),
    }
    assert any(
        item.fit_method == "LOCAL_TWO_PERIODICITY_EQ15" for item in field.torsion_fourier_parameters
    )
    assert any(
        item.fit_method == "PHASE_FLEXIBLE_FALLBACK" for item in field.torsion_fourier_parameters
    )
    for torsion in field.torsion_fourier_parameters:
        q_qm = field.equilibrium_values[torsion.primitive_indices[0]]
        energy, gradient, curvature = evaluate_torsion_fourier_parameter(
            torsion,
            q_qm,
        )
        assert energy == pytest.approx(0.0, abs=1.0e-12)
        assert gradient == pytest.approx(torsion.gradient_at_qm, abs=1.0e-12)
        assert curvature == pytest.approx(torsion.local_curvature, abs=1.0e-12)
        assert torsion.fit_method in {
            "LOCAL_TWO_PERIODICITY_EQ15",
            "PHASE_FLEXIBLE_FALLBACK",
        }
        assert torsion.requires_scan == (torsion.fit_method == "PHASE_FLEXIBLE_FALLBACK")
        if torsion.fit_method == "LOCAL_TWO_PERIODICITY_EQ15":
            assert len(torsion.terms) == 2
            assert all(term.sine_coefficient == pytest.approx(0.0) for term in torsion.terms)
        else:
            assert len(torsion.terms) == 1
            assert torsion.terms[0].parameter_source == ("PHASE_FLEXIBLE_ILL_CONDITIONED_FALLBACK")


def test_torsion_fourier_refit_matches_nonzero_gradient_and_qm_curvature():
    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.0, 1.0, 0.0], [3.2, 1.1, 0.8]])
    primitives = (Primitive("dihedral", (0, 1, 2, 3)),)
    b_matrix = primitive_b_matrix(primitives, coordinates)
    curvature = 0.20
    required_bonded_gradient = 0.03
    nonbonded_gradient_angstrom = -(b_matrix.T[:, 0] * required_bonded_gradient)

    field = derive_primitive_mm_force_field(
        primitives,
        coordinates,
        b_matrix.T @ np.asarray([[curvature]]) @ b_matrix,
        (6, 6, 6, 6),
        hessian_unit="hartree/angstrom^2",
        cartesian_gradient_correction=nonbonded_gradient_angstrom * 0.529177210903,
    )

    assert field.equilibrium_fit_status == "PASS"
    torsion = field.torsion_fourier_parameters[0]
    q_qm = field.equilibrium_values[0]
    energy, gradient, second = evaluate_torsion_fourier_parameter(
        torsion,
        q_qm,
    )
    assert energy == pytest.approx(0.0, abs=1.0e-12)
    assert gradient == pytest.approx(required_bonded_gradient, abs=1.0e-10)
    assert second == pytest.approx(curvature, abs=1.0e-10)


@pytest.mark.parametrize("stretch_form", ("morse", "inverse_distance"))
def test_pic_stretch_functions_match_qm_gradient_and_curvature(stretch_form):
    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    primitives = (Primitive("bond", (0, 1)),)
    b_matrix = primitive_b_matrix(primitives, coordinates)
    curvature = 1.2
    required_gradient = 0.04
    nonbonded_gradient = -(b_matrix.T[:, 0] * required_gradient)
    field = derive_primitive_mm_force_field(
        primitives,
        coordinates,
        b_matrix.T @ np.asarray([[curvature]]) @ b_matrix,
        (6, 6),
        hessian_unit="hartree/angstrom^2",
        cartesian_gradient_correction=nonbonded_gradient * 0.529177210903,
        functional_policy=PrimitiveFunctionalPolicy(stretch_form=stretch_form),
    )
    function = field.functional_parameters[0]
    values = dict(function.parameters)
    r = function.reference_value
    if stretch_form == "morse":
        x_value = np.exp(-values["ALPHA"] * (r - values["R0"]))
        gradient = 2.0 * values["D"] * values["ALPHA"] * x_value * (1.0 - x_value)
        second = 2.0 * values["D"] * values["ALPHA"] ** 2 * x_value * (2.0 * x_value - 1.0)
        assert function.gaussian_function == "MrsStr1"
    else:
        delta = 1.0 / r - 1.0 / values["R0"]
        gradient = -2.0 * values["A"] * delta / r**2
        second = 2.0 * values["A"] / r**4 + 4.0 * values["A"] * delta / r**3
        assert function.gaussian_function is None
    assert gradient == pytest.approx(required_gradient, abs=1.0e-10)
    assert second == pytest.approx(curvature, abs=1.0e-10)


@pytest.mark.parametrize("required_gradient", (0.0, 0.04, -0.04))
def test_pic_generalized_inverse_power_keeps_depth_and_matches_local_jet(
    required_gradient,
):
    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]])
    primitives = (Primitive("bond", (0, 1)),)
    b_matrix = primitive_b_matrix(primitives, coordinates)
    curvature = 1.2
    depth = 0.2
    nonbonded_gradient = -(b_matrix.T[:, 0] * required_gradient)
    field = derive_primitive_mm_force_field(
        primitives,
        coordinates,
        b_matrix.T @ np.asarray([[curvature]]) @ b_matrix,
        (6, 6),
        hessian_unit="hartree/angstrom^2",
        cartesian_gradient_correction=nonbonded_gradient * 0.529177210903,
        functional_policy=PrimitiveFunctionalPolicy(
            stretch_form="inverse_power",
            morse_depth_priors_hartree=(depth,),
        ),
    )
    function = field.functional_parameters[0]
    assert function.form == "inverse_power_stretch"
    assert dict(function.parameters)["D"] == pytest.approx(depth)
    _energy, gradient, second = evaluate_primitive_functional_parameter(
        function,
        function.reference_value,
    )
    assert gradient == pytest.approx(required_gradient, abs=1.0e-10)
    assert second == pytest.approx(curvature, abs=1.0e-10)


def test_pic_cosine_angle_matches_qm_gradient_and_curvature():
    contract = _water_contract()
    angle = contract.primitives[2]
    primitives = (angle,)
    b_matrix = primitive_b_matrix(primitives, WATER_COORDS)
    curvature = 0.4
    required_gradient = -0.03
    nonbonded_gradient = -(b_matrix.T[:, 0] * required_gradient)
    field = derive_primitive_mm_force_field(
        primitives,
        WATER_COORDS,
        b_matrix.T @ np.asarray([[curvature]]) @ b_matrix,
        WATER_ATOMS,
        hessian_unit="hartree/angstrom^2",
        cartesian_gradient_correction=nonbonded_gradient * 0.529177210903,
        functional_policy=PrimitiveFunctionalPolicy(angle_form="cosine"),
    )
    function = field.functional_parameters[0]
    values = dict(function.parameters)
    theta = function.reference_value
    delta_cosine = np.cos(theta) - np.cos(values["THETA0"])
    gradient = -2.0 * values["A"] * delta_cosine * np.sin(theta)
    second = 2.0 * values["A"] * (np.sin(theta) ** 2 - delta_cosine * np.cos(theta))
    assert function.form == "cosine"
    assert function.gaussian_function == "HrmBnd2"
    assert gradient == pytest.approx(required_gradient, abs=1.0e-10)
    assert second == pytest.approx(curvature, abs=1.0e-10)
