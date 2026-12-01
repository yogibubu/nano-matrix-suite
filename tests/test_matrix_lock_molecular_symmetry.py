from __future__ import annotations

import numpy as np

from matrix_rovib import (
    ContractedVibronicModel,
    EquivalentNuclearSpinSet,
    FiniteMolecularSymmetryGroup,
    MolecularSymmetryIrrep,
    read_variational_rovibronic_model,
    solve_variational_rovibronic,
    variational_rovibronic_transitions,
    write_variational_rovibronic_model,
)


def _c3v_group() -> FiniteMolecularSymmetryGroup:
    permutations = (
        (0, 1, 2), (1, 2, 0), (2, 0, 1),
        (1, 0, 2), (0, 2, 1), (2, 1, 0),
    )
    lookup = {row: index for index, row in enumerate(permutations)}
    table = tuple(
        tuple(lookup[tuple(left[right[index]] for index in range(3))] for right in permutations)
        for left in permutations
    )
    return FiniteMolecularSymmetryGroup(
        name="C3v(M)",
        operations=("E", "C3", "C3^2", "(12)", "(23)", "(13)"),
        multiplication_table=table,
        irreps=(
            MolecularSymmetryIrrep("A1", 1, (1, 1, 1, 1, 1, 1)),
            MolecularSymmetryIrrep("A2", 1, (1, 1, 1, -1, -1, -1)),
            MolecularSymmetryIrrep("E", 2, (2, -1, -1, 0, 0, 0)),
        ),
        nuclear_spin_sets=(EquivalentNuclearSpinSet("H3", 1, permutations),),
    )


def test_nonabelian_products_spin_weights_and_selection_rules():
    group = _c3v_group()
    assert group.direct_product("E", "E") == {"A1": 1, "A2": 1, "E": 1}
    assert group.nuclear_spin_decomposition() == {"A1": 4, "E": 2}
    assert group.nuclear_spin_statistical_weight("A2", "A2") == 4
    assert group.nuclear_spin_statistical_weight("E", "A2") == 4
    assert group.contains_scalar("A1", "E", "E")
    assert not group.contains_scalar("A1", "A2", "E")
    assert FiniteMolecularSymmetryGroup.from_dict(group.to_dict()) == group


def test_nonabelian_character_projector_builds_e_isotypic_space():
    group = _c3v_group()
    representation = []
    for permutation in group.nuclear_spin_sets[0].permutations:
        matrix = np.zeros((3, 3))
        for source, target in enumerate(permutation):
            matrix[target, source] = 1.0
        representation.append(matrix)
    projector = group.projector(representation, "E")
    basis = group.symmetry_basis(representation, "E")
    assert np.trace(projector).real == 2.0
    assert basis.shape == (3, 2)
    assert np.allclose(basis.conj().T @ basis, np.eye(2))


def test_multiple_equivalent_and_inequivalent_spin_sets_have_explicit_bases():
    group = FiniteMolecularSymmetryGroup(
        name="C2(M)",
        operations=("E", "(12)(34)"),
        multiplication_table=((0, 1), (1, 0)),
        irreps=(
            MolecularSymmetryIrrep("A", 1, (1, 1)),
            MolecularSymmetryIrrep("B", 1, (1, -1)),
        ),
        nuclear_spin_sets=(
            EquivalentNuclearSpinSet("H2-left", 1, ((0, 1), (1, 0))),
            EquivalentNuclearSpinSet("H2-right", 1, ((0, 1), (1, 0))),
            EquivalentNuclearSpinSet("X", 1, ((0,), (0,))),
        ),
    )
    assert group.nuclear_spin_decomposition() == {"A": 20, "B": 12}
    representation = group.nuclear_spin_representation()
    assert representation[0].shape == (32, 32)
    bases = {label: group.nuclear_spin_symmetry_basis(label) for label in ("A", "B")}
    assert bases["A"].shape == (32, 20)
    assert bases["B"].shape == (32, 12)
    assert np.allclose(bases["A"].conj().T @ bases["A"], np.eye(20))
    assert np.allclose(bases["B"].conj().T @ bases["B"], np.eye(12))
    assert np.allclose(bases["A"].conj().T @ bases["B"], 0.0)


def test_nonabelian_projectors_run_in_production_rovibronic_solver(tmp_path):
    group = _c3v_group()
    representation = []
    for permutation in group.nuclear_spin_sets[0].permutations:
        matrix = np.zeros((3, 3))
        for source, target in enumerate(permutation):
            matrix[target, source] = 1.0
        representation.append(matrix)
    zero1 = tuple(np.zeros((1, 1), dtype=complex) for _ in range(3))
    zero3 = tuple(np.zeros((3, 3), dtype=complex) for _ in range(3))
    model = ContractedVibronicModel(
        vibronic_hamiltonian_MHz=np.zeros((3, 3)),
        electronic_angular_momentum=zero3,
        lam_angular_momentum=zero1,
        two_S=0,
        rotational_metric_MHz=np.diag((10.0, 9.0, 8.0)),
        transition_dipoles_D=(np.zeros((3, 3)), np.zeros((3, 3)), np.eye(3)),
        symmetry_group=group,
        vibronic_symmetry_representation=tuple(representation),
        dipole_irreps=("E", "E", "A1"),
        required_total_irrep="A1",
    )
    result = solve_variational_rovibronic(model, two_j_values=(0, 2))
    assert {(block.two_J, block.irrep) for block in result.blocks} == {
        (0, "A1"), (0, "E"), (2, "A1"), (2, "E")
    }
    assert {block.nuclear_spin_weight for block in result.blocks} == {4}
    lines = variational_rovibronic_transitions(result)
    assert lines
    assert all(line["lower_irrep"] == line["upper_irrep"] for line in lines)
    restored = read_variational_rovibronic_model(
        write_variational_rovibronic_model(tmp_path / "symmetry.npz", model)
    )
    assert restored.symmetry_group == group
    assert restored.dipole_irreps == ("E", "E", "A1")
