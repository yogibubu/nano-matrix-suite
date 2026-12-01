from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from matrix_rovib import (
    FiniteMolecularSymmetryGroup,
    G36TwoTopAction,
    InternalRotorLAM,
    LAMRotationSymmetry,
    MolecularSymmetryIrrep,
    MultiTopRAMParameters,
    RovibrationalSymmetryAction,
    ram_multi_top_surface,
    solve_lam_rotation,
)


def _permutation(size: int, *cycles: tuple[int, ...]) -> tuple[int, ...]:
    images = list(range(size))
    for cycle in cycles:
        for index, source in enumerate(cycle):
            images[source] = cycle[(index + 1) % len(cycle)]
    return tuple(images)


def _two_top_action(nuclei: int = 6) -> G36TwoTopAction:
    exchange_cycles = [(0, 3), (1, 4), (2, 5)]
    if nuclei == 8:
        exchange_cycles.append((6, 7))
    return G36TwoTopAction.from_generators(
        rotor_a_cycle=_permutation(nuclei, (0, 1, 2)),
        rotor_b_cycle=_permutation(nuclei, (3, 4, 5)),
        top_exchange=_permutation(nuclei, *exchange_cycles),
        simultaneous_torsion_reversal=_permutation(nuclei, (1, 2), (4, 5)),
        two_I=1,
    )


def test_published_dmtp_generators_give_the_complete_order_36_group():
    # The eight protons are the two methyl triplets plus the ring-H pair.
    action = _two_top_action(8)
    assert len(action.group.operations) == 36
    assert sorted(item.dimension for item in action.group.irreps) == [1, 1, 1, 1, 2, 2, 2, 2, 4]
    spin_representation = action.group.nuclear_spin_representation()
    assert len(spin_representation) == 36
    assert spin_representation[0].shape == (256, 256)
    assert sum(
        multiplicity * action.group.irrep(label).dimension
        for label, multiplicity in action.group.nuclear_spin_decomposition().items()
    ) == 256


def test_g36_action_on_torsion_rotation_states_is_unitary_and_complete():
    action = _two_top_action()
    modes = tuple((left, right) for left in range(-1, 2) for right in range(-1, 2))
    state_representation = action.rovibrational_representation(modes, J=1)
    dimension = len(modes) * 3
    bases = tuple(
        action.group.symmetry_basis(state_representation, irrep)
        for irrep in action.group.labels
    )
    complete_basis = np.column_stack(bases)
    assert complete_basis.shape == (dimension, dimension)
    assert np.allclose(complete_basis.conj().T @ complete_basis, np.eye(dimension), atol=1e-10)
    assert all(np.allclose(matrix.conj().T @ matrix, np.eye(dimension), atol=1e-10)
               for matrix in state_representation)


def test_g36_hamiltonian_is_reduced_to_exact_isotypic_spectral_blocks():
    action = _two_top_action()
    modes = tuple((left, right) for left in range(-1, 2) for right in range(-1, 2))
    representation = action.rovibrational_representation(modes, J=1)
    rng = np.random.default_rng(20261017)
    seed = rng.normal(size=(27, 27)) + 1j * rng.normal(size=(27, 27))
    seed = 0.5 * (seed + seed.conj().T)
    hamiltonian = sum(
        matrix.conj().T @ seed @ matrix for matrix in representation
    ) / len(representation)

    blocks = action.diagonalize_rovibrational_blocks(hamiltonian, modes, J=1)
    block_energies = np.sort(np.concatenate([block.energies for block in blocks]))
    reference_energies = np.linalg.eigvalsh(hamiltonian)
    assert np.allclose(block_energies, reference_energies, atol=1e-10)
    for block in blocks:
        residual = hamiltonian @ block.eigenvectors - block.eigenvectors * block.energies
        assert np.max(np.abs(residual), initial=0.0) < 1e-9

    nonsymmetric = hamiltonian.copy()
    nonsymmetric[0, 0] += 1.0
    with np.testing.assert_raises_regex(ValueError, "not invariant"):
        action.diagonalize_rovibrational_blocks(nonsymmetric, modes, J=1)


def test_g36_action_projects_the_production_product_dvr_and_labels_levels():
    action = _two_top_action()
    symmetry = action.dvr_lam_rotation_symmetry((3, 3), (0, 1))
    top = InternalRotorLAM("methyl", 1000.0, (0.0, 0.0, 0.0), 100.0)
    surface = ram_multi_top_surface(
        MultiTopRAMParameters(2000.0, 2000.0, 2000.0, (top, top)),
        grid_sizes=(3, 3),
    )
    result = solve_lam_rotation(
        surface,
        j_values=(0, 1),
        lam_state_count=9,
        rovibrational_symmetry=symmetry,
    )
    assert "symmetry-blocked" in result.diagonalizer_backends
    assert result.hermiticity_error_MHz < 1.0e-9
    assert all(level.rovibrational_irrep for block in result.blocks.values() for level in block.levels)
    assert sum(len(block.levels) for block in result.blocks.values()) == 36


def test_g36_dipole_irreps_and_selection_rules_follow_the_character_table():
    action = _two_top_action()
    dipole = action.dipole_component_irreps()
    assert dipole == {"a": "A2A1", "b": "A1A2", "c": "A2A2"}
    for component, irrep in dipole.items():
        assert action.electric_dipole_allowed("A1A1", irrep, component)
        assert not action.electric_dipole_allowed("A1A1", "A1A1", component)


def test_g36_rejects_inconsistent_top_exchange_generator():
    with np.testing.assert_raises_regex(ValueError, "G36 relation"):
        G36TwoTopAction.from_generators(
            rotor_a_cycle=_permutation(6, (0, 1, 2)),
            rotor_b_cycle=_permutation(6, (3, 4, 5)),
            top_exchange=tuple(range(6)),
            simultaneous_torsion_reversal=_permutation(6, (1, 2), (4, 5)),
        )


def test_generic_symmetry_action_supports_a_group_other_than_g36():
    # C2 with its two one-dimensional irreducible representations.
    group = FiniteMolecularSymmetryGroup(
        name="C2",
        operations=("E", "C2"),
        multiplication_table=((0, 1), (1, 0)),
        irreps=(
            MolecularSymmetryIrrep("A", 1, (1, 1)),
            MolecularSymmetryIrrep("B", 1, (1, -1)),
        ),
        identity_irrep="A",
    )
    rotation = (np.eye(2), np.diag((1.0, -1.0)))
    action = RovibrationalSymmetryAction(group, rotation)
    hamiltonian = np.diag((2.0, 5.0))
    blocks = action.diagonalize(hamiltonian)
    assert [block.irrep for block in blocks] == ["A", "B"]
    assert np.allclose(np.concatenate([block.energies for block in blocks]), (2.0, 5.0))

    product = RovibrationalSymmetryAction.tensor_product(group, rotation, rotation)
    assert product.operations[1].shape == (4, 4)


def test_dvr_symmetry_rejects_a_contraction_that_breaks_group_closure():
    group = FiniteMolecularSymmetryGroup(
        name="C2",
        operations=("E", "C2"),
        multiplication_table=((0, 1), (1, 0)),
        irreps=(
            MolecularSymmetryIrrep("A", 1, (1, 1)),
            MolecularSymmetryIrrep("B", 1, (1, -1)),
        ),
        identity_irrep="A",
    )
    reflection = np.eye(4)
    reflection[[0, 1]] = reflection[[1, 0]]
    symmetry = LAMRotationSymmetry(
        group,
        (np.eye(4), reflection),
        {0: (np.ones((1, 1)), np.ones((1, 1)))},
    )
    with np.testing.assert_raises_regex(ValueError, "not closed"):
        symmetry.contracted_action(np.eye(4)[:, :1], J=0)


def test_primary_dmtp_assigned_lines_are_complete_and_source_exclusion_is_preserved():
    root = Path(__file__).resolve().parents[1]
    line_path = root / "tests/fixtures/lock/dmtp_g36_table_s5.csv"
    provenance_path = root / "tests/fixtures/lock/dmtp_g36_table_s5.provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    with line_path.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    included = [row for row in records if row["included_in_published_fit"] == "true"]
    excluded = [row for row in records if row["included_in_published_fit"] == "false"]
    residual_rms = float(np.sqrt(np.mean([
        float(row["XIAM_residual_kHz"]) ** 2 for row in included
    ])))
    assert len(records) == 158
    assert len(included) == 157
    assert len(excluded) == 1
    assert excluded[0]["source_footnote"] == "a"
    assert excluded[0]["upper_J"] == "4"
    assert excluded[0]["XIAM_residual_kHz"] == "121.4"
    assert provenance["primary_reference"].endswith("10.1039/C5CP03513A")
    assert provenance["supplement_pdf_sha256"] == (
        "f308fda629bc100df76168f66b03f9a01fd6160d852bc82d05c50d6449f92c91"
    )
    assert abs(residual_rms - provenance[
        "recomputed_rms_of_included_published_XIAM_residuals_kHz"
    ]) < 1e-12


def test_general_k_contraction_handles_full_nonabelian_g36_action():
    from dataclasses import replace
    action = _two_top_action()
    symmetry = action.dvr_lam_rotation_symmetry((3, 3), (0, 1))
    top = InternalRotorLAM("rotor", 1000.0, (0.0, 0.0, 0.0), 100.0)
    # A full molecular representation replaces independent legacy translation
    # labels; its operations may mix their conjugate components.
    surface = replace(ram_multi_top_surface(
        MultiTopRAMParameters(2000.0, 2000.0, 2000.0, (top, top)), grid_sizes=(3, 3)),
        lam_symmetry_orders=(1, 1))
    reference = solve_lam_rotation(surface, j_values=(0, 1), lam_state_count=9,
        rovibrational_symmetry=symmetry)
    contracted = solve_lam_rotation(surface, j_values=(0, 1), lam_state_count=9,
        rovibrational_symmetry=symmetry, k_contraction_states=1)
    for J, block in contracted.blocks.items():
        np.testing.assert_allclose(block.energies_MHz,
            reference.blocks[J].energies_MHz[:len(block.energies_MHz)], atol=1e-8)
        assert all(level.rovibrational_irrep for level in block.levels)
        assert contracted.k_contractions[J].diagnostics['group_closed']
