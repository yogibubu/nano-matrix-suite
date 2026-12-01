from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from matrix_rovib import (
    CALPGMOperatorCode,
    assign_calpgm_aggregate_eigenvectors,
    angular_momentum_operators,
    build_calpgm_aggregate_state_registry,
    build_calpgm_coupled_basis,
    build_calpgm_native_fit_observations,
    collapse_calpgm_native_blends,
    calpgm_fourier_modulate,
    calpgm_fourier_options,
    calpgm_fourier_rho_values,
    calpgm_selected_k_modulate,
    calpgm_native_matrix,
    calpgm_wang_transform,
    calpgm_rotational_projection,
    calpgm_spin_angular_momentum_operators,
    calpgm_spin_rotational_projection,
    calpgm_spin_twice_from_model,
    calpgm_vibrational_projection,
    decode_calpgm_aggregate_label,
    decode_calpgm_identifier,
    parse_calpgm_fit,
    qualify_calpgm_native_reproduction,
    read_calpgm_native_inventory,
    read_calpgm_assigned_lines,
    read_calpgm_aggregate_map,
    read_calpgm_parameters,
    solve_calpgm_native,
)
from matrix_rovib.calpgm_directional import (
    _equivalent_nuclear_state,
    directional_route,
    equivalent_spin_tensor_factor,
)
from matrix_rovib.calpgm_coupled import compile_calpgm_coupled_block
import numpy as np


FIXTURES = Path(__file__).parent / "fixtures" / "lock"


def test_calpgm_unresolved_blends_and_general_equivalent_spin_contraction():
    observations = [
        {"label": "a", "lower": {"F": 0, "level": 0},
         "upper": {"F": 1, "level": 0}, "frequency_MHz": 10.0,
         "uncertainty_MHz": 0.1, "blend_weight": 1.0},
        {"label": "b", "lower": {"F": 0, "level": 0},
         "upper": {"F": 1, "level": 1}, "frequency_MHz": 10.0,
         "uncertainty_MHz": 0.1, "blend_weight": 3.0},
    ]
    blend = collapse_calpgm_native_blends(observations)
    assert len(blend) == 1
    assert [item["weight"] for item in blend[0]["components"]] == [0.25, 0.75]
    qualified = qualify_calpgm_native_reproduction(
        blend, {(0, 0): 0.0, (1, 0): 7.0, (1, 1): 11.0}, rms_limit_MHz=0.01
    )
    assert qualified["native_reproduction_qualified"]
    assert equivalent_spin_tensor_factor(
        1, 1, 1, 1, 2, 2, 1, 1, 1, 0, 0, (2, 2)
    ) == pytest.approx(1.0 / 3.0)


def test_equivalent_spin_multiplicity_is_explicit_and_orthonormal():
    spins = (1,) * 6
    first = _equivalent_nuclear_state(spins, 0, 3, 0, 0)
    second = _equivalent_nuclear_state(spins, 0, 3, 0, 1)
    assert np.vdot(first, first) == pytest.approx(1.0)
    assert np.vdot(second, second) == pytest.approx(1.0)
    assert np.vdot(first, second) == pytest.approx(0.0, abs=1.0e-12)
    with pytest.raises(ValueError, match="exceeds sector rank"):
        _equivalent_nuclear_state(spins, 0, 3, 0, 10)


def test_ch3o_calpgm_model_preserves_aggregate_spin_quantum_number():
    model = read_calpgm_parameters(FIXTURES / "ch3o_2025_spfit.par")
    lines = read_calpgm_assigned_lines(FIXTURES / "ch3o_2025_spfit.lin")

    assert model["control"]["parameter_count"] == 38
    assert len(model["parameters"]) == 38
    assert len(model["options"]) == 2
    assert model["options"][0]["symmetric_top"]
    assert model["options"][0]["itot_basis"]
    assert calpgm_spin_twice_from_model(model) == (1, 1, 1, 1)
    assert len(lines) == 971
    assert sum(item["frequency_MHz"] != 0.0 and item["frequency_MHz"] <= 371000.0 for item in lines) == 559
    assert sum(item["frequency_MHz"] > 371000.0 for item in lines) == 411
    assert tuple(lines[0]["upper"]) == ("N", "K", "v", "nn", "F")
    assert "nn" in lines[0]["lower"]


def test_ch3o_published_spfit_artifact_is_parseable():
    fit = parse_calpgm_fit(FIXTURES / "ch3o_2025_spfit.fit")

    assert fit["rms_residual_MHz"] == pytest.approx(0.097572)
    assert fit["normalized_rms_after_update"] > 0.0


def test_ch3o_aggregate_spin_map_expands_every_printed_line_label():
    aggregate = read_calpgm_aggregate_map(FIXTURES / "ch3o_2025_spfit.fit")
    lines = read_calpgm_assigned_lines(FIXTURES / "ch3o_2025_spfit.lin")
    aggregate_schema = json.loads(
        (FIXTURES.parents[2] / "docs/schemas/matrix.lock.calpgm_aggregate_map.v1.json").read_text()
    )

    Draft202012Validator(aggregate_schema).validate(aggregate)
    assert aggregate["itot_basis"]
    assert aggregate["unique_state_count"] == 32
    assert len(aggregate["entries"]) == 128
    decoded = [
        decode_calpgm_aggregate_label(state, aggregate)
        for line in lines if line["frequency_MHz"] != 0.0
        for state in (line["upper"], line["lower"])
    ]
    assert len(decoded) == 1940
    registry = build_calpgm_aggregate_state_registry(lines, aggregate)
    assert len(registry) == 1019
    counters: dict[int, int] = {}
    assignments = []
    for key in registry:
        block = key[-1]
        level = counters.get(block, 0)
        counters[block] = level + 1
        assignments.append({
            "state_key": list(key), "block": block,
            "eigenvector_index": level, "projection": 1.0,
        })
    observations = build_calpgm_native_fit_observations(lines, assignments)
    assert len(observations) == 970
    assert all(set(item["upper"]) == {"F", "level"} for item in observations)
    assert len(build_calpgm_coupled_basis(aggregate, 0)) == 32
    assert len(build_calpgm_coupled_basis(aggregate, 9)) == 608
    assert len(build_calpgm_coupled_basis(aggregate, 17, n_max=15)) == 62
    state = decode_calpgm_aggregate_label(
        {"N": 1, "K": 0, "v": 1, "nn": 6, "F": 1}, aggregate
    )
    assert state["coupled_angular_momenta"] == [1.5]
    assert state["nuclear_permutation_symmetry"] == 4
    assert state["I_tot"] == 0.5
    with pytest.raises(ValueError, match="inconsistent aggregate label"):
        decode_calpgm_aggregate_label(
            {"N": 2, "K": 0, "v": 1, "nn": 6, "F": 1}, aggregate
        )


def test_calpgm_aggregate_projection_sort_matches_idiag_greedy_order():
    labels = [
        {"N": 1, "K": -1, "v": 0, "nn": 5, "F": 1},
        {"N": 1, "K": 1, "v": 0, "nn": 5, "F": 1},
        {"N": 1, "K": 0, "v": 0, "nn": 6, "F": 1},
    ]
    angle = 0.31
    vectors = np.asarray([
        [0.0, np.cos(angle), -np.sin(angle)],
        [0.0, np.sin(angle), np.cos(angle)],
        [1.0, 0.0, 0.0],
    ])
    assigned = assign_calpgm_aggregate_eigenvectors(vectors, labels)

    assert [item["state_key"] for item in assigned] == [
        [1, -1, 0, 5, 1],
        [1, 1, 0, 5, 1],
        [1, 0, 0, 6, 1],
    ]
    assert [item["eigenvector_index"] for item in assigned] == [1, 2, 0]
    assert [item["idiag_index"] for item in assigned] == [0, 1, 2]
    assert assigned[2]["projection"] == pytest.approx(1.0)
    assert assigned[0]["projection_gap"] > 0.7


def test_calpgm_wang_basis_uses_signed_k_for_b_axis_parity():
    labels, transform = calpgm_wang_transform(3)
    raw_k = tuple(range(-3, 4))
    rotation_b = np.zeros((7, 7))
    for column, K in enumerate(raw_k):
        rotation_b[raw_k.index(-K), column] = (-1.0) ** (3 - K)

    assert labels == raw_k
    assert np.allclose(transform.T @ transform, np.eye(7))
    parity = np.diag(transform.T @ rotation_b @ transform)
    assert np.allclose(parity, [-1, -1, -1, -1, 1, 1, 1])


def test_calpgm_native_reproduction_is_declared_only_after_numerical_qualification():
    observations = [{
        "label": "one",
        "lower": {"J": 0, "level": 0},
        "upper": {"J": 1, "level": 0},
        "frequency_MHz": 10.0,
        "uncertainty_MHz": 0.1,
    }]
    passed = qualify_calpgm_native_reproduction(
        observations, {(0, 0): 2.0, (1, 0): 12.0}, rms_limit_MHz=0.01
    )
    failed = qualify_calpgm_native_reproduction(
        observations, {(0, 0): 2.0, (1, 0): 12.2}, rms_limit_MHz=0.01
    )

    assert passed["native_reproduction_qualified"]
    assert passed["rms_residual_MHz"] == pytest.approx(0.0)
    assert not failed["native_reproduction_qualified"]
    assert failed["rms_residual_MHz"] == pytest.approx(0.2)


def test_ch3o_native_operator_coverage_is_explicit_and_hermitian():
    inventory = read_calpgm_native_inventory(FIXTURES / "ch3o_2025_spfit.par")
    schema = json.loads(
        (FIXTURES.parents[2] / "docs/schemas/matrix.lock.calpgm_operator_inventory.v1.json").read_text()
    )

    assert inventory["all_identifiers_decoded"]
    assert inventory["spin_twice"] == [1, 1, 1, 1]
    assert inventory["native_matrix_coverage"] == {
        "complete": 38,
        "partial": 0,
        "fraction": 1.0,
    }
    Draft202012Validator(schema).validate(inventory)
    momenta = angular_momentum_operators(4)
    for item in inventory["operators"]:
        code = decode_calpgm_identifier(item["identifier"], state_count=2)
        matrix = calpgm_native_matrix(
            code, momenta, state_count=2, spin_twice=tuple(inventory["spin_twice"])
        )
        assert np.all(np.isfinite(matrix))
        assert np.allclose(matrix, matrix.conj().T)


def test_signed_l_getmask_keeps_symmetry_diagonal_l_doublet_elements():
    model = read_calpgm_parameters(FIXTURES / "ch3o_2025_spfit.par")
    aggregate = read_calpgm_aggregate_map(FIXTURES / "ch3o_2025_spfit.fit")
    block = compile_calpgm_coupled_block(model, aggregate, 1)
    h1 = next(operator for operator in block.operators if operator.label == "h1")

    assert h1.symmetry_pieces
    assert any(piece.row == piece.column for piece in h1.symmetry_pieces)
    assert any(piece.row != piece.column for piece in h1.symmetry_pieces)


def test_calpgm_identifier_accepts_multidigit_fourier_field():
    code = decode_calpgm_identifier(11000200000, state_count=8)
    assert code.fourier_flag == 11
    assert code.projection_type == 20
    assert code.vibrational_upper == 0
    assert code.vibrational_lower == 0
    constrained = decode_calpgm_identifier(-11000000055, state_count=8)
    assert constrained.fourier_flag == 11
    assert constrained.vibrational_upper == 5
    assert constrained.vibrational_lower == 5
    assert constrained.ratio_constrained


def test_calpgm_fourier_provider_reproduces_specfc_for_general_k_pairs():
    cosine = CALPGMOperatorCode(1, 1, 0, 0, 0, 0, 0, 0, 0, 0)
    sine = CALPGMOperatorCode(1, 11, 0, 0, 0, 0, 0, 0, 0, 0)
    k = np.asarray((-1, 0, 1))
    carrier = np.ones((3, 3), dtype=complex)

    actual_cosine = calpgm_fourier_modulate(
        cosine, carrier, k, k, 0.3, 0.3, g12_phase=True
    )
    ki, kj = np.meshgrid(k, k, indexing="ij")
    alternate_kj = np.where(np.abs(ki - kj) == 0, kj, -kj)
    expected = np.cos(np.pi * 0.3 * (ki + alternate_kj) / 3.0)
    expected *= np.where((np.minimum(ki, kj) & 1) != 0, -1.0, 1.0)
    assert np.allclose(actual_cosine, expected)

    actual_sine = calpgm_fourier_modulate(sine, carrier, k, k, -0.3, 0.3)
    expected_sine = np.sin(0.5 * np.pi * 0.3 * (ki + alternate_kj) / 3.0)
    assert np.allclose(actual_sine, expected_sine)


def test_calpgm_fourier_context_is_inferred_from_model_without_group_name():
    model = {
        "options": [{"nvib": 2, "extended_options": 50}],
        "parameters": [
            {"identifier": 910099, "value": 0.31},
            {"identifier": 910000, "value": -0.27},
        ],
    }

    assert calpgm_fourier_options(model) == (False, True)
    assert calpgm_fourier_rho_values(model) == pytest.approx((-0.27, 0.31))


def test_calpgm_nofc_selects_even_odd_and_quasi_diagonal_k_average():
    even = CALPGMOperatorCode(1, 2, 0, 0, 0, 4, 0, 0, 0, 0)
    signed_k = np.arange(-3, 4)
    carrier = np.ones((7, 7), dtype=complex)
    selected = calpgm_selected_k_modulate(
        even, carrier, signed_k, signed_k
    )
    ki, kj = np.meshgrid(signed_k, signed_k, indexing="ij")
    effective_ket = np.where(np.abs(ki - kj) == 2, kj, -kj)
    assert np.array_equal(selected != 0.0, np.abs(ki + effective_ket) == 4)

    odd = CALPGMOperatorCode(1, 2, 0, 0, 0, 40, 0, 0, 0, 0)
    odd_selected = calpgm_selected_k_modulate(
        odd, carrier, signed_k, signed_k
    )
    odd_effective_ket = np.where(np.abs(ki - kj) == 1, kj, -kj)
    assert np.array_equal(
        odd_selected != 0.0, np.abs(ki + odd_effective_ket) == 3
    )

    positive_k = np.asarray((1, 5))
    quasi = calpgm_selected_k_modulate(
        even, np.ones((2, 2)), positive_k, positive_k
    )
    assert quasi[0, 1] == pytest.approx(1.0)
    assert quasi[1, 0] == pytest.approx(1.0)


def test_calpgm_nofc_model_requires_no_rho_and_selects_only_requested_k():
    for spin_degeneracy_code in (0, 1):
        model = {
            "options": [{
                "nvib": 1,
                "spin_degeneracy_code": spin_degeneracy_code,
                "extended_options": 20,
                "k_min": 0,
                "k_max": 99,
                "weight_positive": 2,
                "weight_negative": 2,
                "symmetry_axis": 2,
                "itot_basis": False,
            }],
            "parameters": [{
                "identifier": 2_000_000_000,
                "value": 7.0,
                "label": "Kavg2",
            }],
        }

        result = solve_calpgm_native(model, J_values=(3,), levels_per_block=None)
        energies = result.blocks[0].energies_MHz
        assert np.count_nonzero(np.isclose(energies, 7.0)) == 2
        assert np.count_nonzero(np.isclose(energies, 0.0)) == 5


def test_calpgm_signed_l_phase_route_depends_only_on_quantum_numbers():
    for magnitude in (1, 2, 3):
        l_values = (magnitude, -magnitude)
        positive = CALPGMOperatorCode(
            1, 11, 0, 0, 0, 20, 0, 0, 0, 0
        )
        negative = CALPGMOperatorCode(
            1, 11, 0, 0, 0, 20, 0, 0, 1, 1
        )

        positive_route = directional_route(positive, l_values, 2)
        negative_route = directional_route(negative, l_values, 2)

        assert positive_route is not None
        assert negative_route is not None
        assert not positive_route.lz_operator
        assert negative_route.lz_operator
        assert negative_route.block_symmetries == tuple(
            3 - symmetry for symmetry in positive_route.block_symmetries
        )
        assert negative_route.odd_order != positive_route.odd_order


def test_calpgm_reduced_solver_is_general_for_synthetic_signed_l_models():
    option = {
        "spin_degeneracy_code": 1,
        "k_min": 0,
        "k_max": 99,
        "weight_positive": 2,
        "weight_negative": 2,
        "symmetry_axis": 2,
        "extended_options": 50,
        "itot_basis": False,
    }
    model = {
        "options": [
            {**option, "nvib": 2, "e_state_weight": 199},
            {**option, "nvib": 1, "e_state_weight": 299},
        ],
        "parameters": [
            {"identifier": 910099, "value": 0.271},
            {"identifier": 1099, "value": 10000.0},
            {"identifier": 199, "value": 5000.0},
            {"identifier": 40099, "value": 100.0},
            {"identifier": 11000200000, "value": 3.2},
            {"identifier": 1000200011, "value": -1.7},
            {"identifier": 12000600000, "value": 0.4},
            {"identifier": 2000600011, "value": -0.2},
        ],
    }

    result = solve_calpgm_native(
        model, J_values=range(1, 7), levels_per_block=None
    )

    assert all(
        block.coupled_block is not None
        for block in result.compiled_blocks.values()
    )
    assert all(block.block_quantum_number == "J" for block in result.blocks)
    assert [block.dimension for block in result.blocks] == [6, 10, 14, 18, 22, 26]
    for block in result.blocks:
        assert np.all(np.isfinite(block.energies_MHz))
        assert np.max(block.residual_norms_MHz) < 1.0e-8


def test_calpgm_spin_replacement_is_general_for_arbitrary_spin_sizes():
    momenta = angular_momentum_operators(2)
    spin_twice = (2, 1)
    spin_one = calpgm_spin_angular_momentum_operators(2)
    spin_two = calpgm_spin_angular_momentum_operators(1)
    rotation_identity = np.eye(5)
    spin_identity = np.eye(6)
    first = tuple(np.kron(rotation_identity, np.kron(value, np.eye(2))) for value in spin_one)
    second = tuple(np.kron(rotation_identity, np.kron(np.eye(3), value)) for value in spin_two)
    rotation = tuple(np.kron(value, spin_identity) for value in momenta)

    one_spin = decode_calpgm_identifier(10010000, state_count=2)
    one_matrix = calpgm_spin_rotational_projection(one_spin, momenta, spin_twice)
    assert np.allclose(one_matrix, rotation[0] @ first[0])

    axial_spin = decode_calpgm_identifier(10200000, state_count=2)
    assert np.allclose(
        calpgm_spin_rotational_projection(axial_spin, momenta, spin_twice), first[0]
    )
    anisotropic = decode_calpgm_identifier(10040001, state_count=2)
    assert np.allclose(
        calpgm_spin_rotational_projection(anisotropic, momenta, spin_twice),
        2.0 * (rotation[2] @ first[1] - rotation[1] @ first[2]),
    )
    off_diagonal = decode_calpgm_identifier(100610010, state_count=2)
    assert np.allclose(
        calpgm_spin_rotational_projection(off_diagonal, momenta, spin_twice),
        rotation[0] @ first[2] + rotation[1] @ first[0],
    )

    two_spin = decode_calpgm_identifier(120010000, state_count=2)
    two_matrix = calpgm_spin_rotational_projection(two_spin, momenta, spin_twice)
    scalar = sum(left @ right for left, right in zip(first, second, strict=True))
    assert np.allclose(two_matrix, first[0] @ second[0] - scalar / 3.0)
    spin_spin = decode_calpgm_identifier(120000000, state_count=2)
    assert np.allclose(
        calpgm_spin_rotational_projection(spin_spin, momenta, spin_twice), scalar
    )
    spin_spin_anisotropic = decode_calpgm_identifier(120040001, state_count=2)
    assert np.allclose(
        calpgm_spin_rotational_projection(spin_spin_anisotropic, momenta, spin_twice),
        2.0 * (first[1] @ second[1] - first[2] @ second[2]),
    )

    n2 = sum(value @ value for value in rotation)
    n_dot_s = (
        rotation[0] @ first[0]
        + rotation[2] @ first[1]
        + rotation[1] @ first[2]
    )
    nz_sz_n2 = decode_calpgm_identifier(5000100, state_count=2)
    assert np.allclose(
        calpgm_spin_rotational_projection(nz_sz_n2, momenta, spin_twice),
        rotation[0] @ first[0] @ n2,
    )
    n_dot_s_n2 = decode_calpgm_identifier(1000100, state_count=2)
    assert np.allclose(
        calpgm_spin_rotational_projection(n_dot_s_n2, momenta, spin_twice),
        n_dot_s @ n2,
    )


def test_calpgm_higher_rank_spin_replacement_uses_the_tensor_derivative():
    momenta = angular_momentum_operators(3)
    spin_twice = (2,)
    spin = calpgm_spin_angular_momentum_operators(2)
    rotation_identity = np.eye(7)
    spin_identity = np.eye(3)
    rotation = tuple(np.kron(value, spin_identity) for value in momenta)
    embedded_spin = tuple(np.kron(rotation_identity, value) for value in spin)
    code = CALPGMOperatorCode(1, 0, 0, 1, 0, 5, 0, 0, 0, 0)
    matrix = calpgm_spin_rotational_projection(code, momenta, spin_twice)

    spin_free = CALPGMOperatorCode(1, 0, 0, 0, 0, 5, 0, 0, 0, 0)
    step = 1.0e-5
    plus = calpgm_rotational_projection(
        spin_free,
        (rotation[0] + step * embedded_spin[0],
         rotation[1] + step * embedded_spin[2],
         rotation[2] + step * embedded_spin[1]),
    )
    minus = calpgm_rotational_projection(
        spin_free,
        (rotation[0] - step * embedded_spin[0],
         rotation[1] - step * embedded_spin[2],
         rotation[2] - step * embedded_spin[1]),
    )
    finite_difference = (plus - minus) / (2.0 * step * code.projection_rank)
    assert np.allclose(matrix, finite_difference, atol=2.0e-8)


def test_calpgm_ns_extension_decodes_nz_sz_without_a_molecule_specific_rule():
    code = decode_calpgm_identifier(5000100, state_count=2)

    assert code.n_z_s_z
    assert code.n_dot_s_power == 0
    assert code.n_square_power == 1


def test_calpgm_spin_replacement_covers_every_tesseral_projection_family():
    momenta = angular_momentum_operators(2)
    spin_twice = (1, 2)

    for projection_type in range(80):
        one_spin = CALPGMOperatorCode(
            1, 0, 0, 2, 0, projection_type, 0, 0, 0, 0
        )
        matrices = [calpgm_spin_rotational_projection(one_spin, momenta, spin_twice)]
        if projection_type == 0 or one_spin.projection_rank >= 2:
            two_spin = CALPGMOperatorCode(
                1, 0, 1, 2, 0, projection_type, 0, 0, 0, 0
            )
            matrices.append(
                calpgm_spin_rotational_projection(two_spin, momenta, spin_twice)
            )
        for matrix in matrices:
            assert np.all(np.isfinite(matrix))
            assert np.allclose(matrix, matrix.conj().T)


def test_calpgm_vibrational_projection_preserves_real_and_imaginary_components():
    real_code = decode_calpgm_identifier(40001, state_count=2)
    imaginary_code = decode_calpgm_identifier(600010, state_count=2)

    real = calpgm_vibrational_projection(real_code, 2)
    imaginary = calpgm_vibrational_projection(imaginary_code, 2)

    assert real[0, 1] == real[1, 0] == pytest.approx(0.5)
    assert imaginary[1, 0] == pytest.approx(imaginary[0, 1].conjugate())
    assert np.allclose(imaginary, imaginary.conj().T)
