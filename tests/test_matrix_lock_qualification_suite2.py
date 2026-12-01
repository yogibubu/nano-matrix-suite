from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from matrix_rovib import (
    ElectronSpin,
    NativeRotorParameters,
    NuclearSpin,
    NuclearSpinSpinCoupling,
    SpinHyperfineModel,
    cartesian_rank2_spherical,
    coupled_nuclear_spin_paths,
    diagonalize_rotor,
    solve_spin_hyperfine_rotor,
    spin_hyperfine_transitions,
)


PARAMETERS = NativeRotorParameters(A_MHz=10_000.0, B_MHz=6_000.0, C_MHz=4_000.0)


def _all_energies(result):
    return np.sort(np.concatenate([block.energies_MHz for block in result.blocks]))


def _six_components(tensor):
    return (
        tensor[0, 0],
        tensor[1, 1],
        tensor[2, 2],
        tensor[0, 1],
        tensor[0, 2],
        tensor[1, 2],
    )


def test_s_one_spin_rotation_has_exact_case_b_triplet_shifts():
    gamma = 10.0
    result = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(electron=ElectronSpin(two_S=2, isotropic_spin_rotation_MHz=gamma)),
        n_values=(1,),
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )
    parent = diagonalize_rotor(PARAMETERS, 1).energies_MHz

    for block, shift in zip(result.blocks, (-2.0 * gamma, -gamma, gamma), strict=True):
        assert block.energies_MHz == pytest.approx(parent + shift, abs=2.0e-11)


def test_rank2_tensor_and_zfs_spectrum_are_covariant_under_axis_rotation():
    rotor = NativeRotorParameters(A_MHz=6_000.0, B_MHz=6_000.0, C_MHz=6_000.0)
    tensor = np.asarray(((2.0, 0.2, 0.3), (0.2, -0.5, 0.4), (0.3, 0.4, -1.5)))
    cyclic = np.roll(np.eye(3), 1, axis=0)
    rotated = cyclic @ tensor @ cyclic.T
    spherical_norms = []
    spectra = []
    for cartesian in (tensor, rotated):
        components = _six_components(cartesian)
        spherical_norms.append(
            sum(abs(value) ** 2 for value in cartesian_rank2_spherical(components).values())
        )
        result = solve_spin_hyperfine_rotor(
            rotor,
            SpinHyperfineModel(
                electron=ElectronSpin(two_S=2, zero_field_splitting_tensor_MHz=components)
            ),
            n_values=(0, 1, 2),
            assembly_backend="python",
            diagonalizer_backend="numpy",
        )
        spectra.append(_all_energies(result))

    assert spherical_norms[0] == pytest.approx(spherical_norms[1], abs=2.0e-14)
    assert spectra[0] == pytest.approx(spectra[1], abs=5.0e-10)


def test_three_nucleus_spectrum_is_invariant_to_coupling_order():
    nuclei = (
        NuclearSpin("A", 2, (2.0, -1.0, -1.0, 0.2, 0.1, -0.1)),
        NuclearSpin("B", 1, fermi_contact_MHz=3.0),
        NuclearSpin("C", 3, (1.5, -0.4, -1.1, -0.1, 0.3, 0.2)),
    )
    pairs = (
        NuclearSpinSpinCoupling("A", "B", 0.4),
        NuclearSpinSpinCoupling("A", "C", -0.2),
        NuclearSpinSpinCoupling("B", "C", 0.1),
    )
    common = dict(
        electron=ElectronSpin(two_S=1, isotropic_spin_rotation_MHz=12.0),
        nuclear_spin_spin=pairs,
    )
    reference = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(nuclei=nuclei, **common),
        n_values=(0, 1),
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )
    reordered = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(nuclei=(nuclei[2], nuclei[0], nuclei[1]), **common),
        n_values=(0, 1),
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )

    assert _all_energies(reference) == pytest.approx(_all_energies(reordered), abs=5.0e-10)


def test_three_equivalent_spin_half_nuclei_have_complete_statistical_multiplicity():
    paths = coupled_nuclear_spin_paths((1, 1, 1))
    multiplicity = Counter(path[-1] for path in paths)

    assert multiplicity == {1: 2, 3: 1}
    assert sum((two_I + 1) * count for two_I, count in multiplicity.items()) == 2**3


def test_complete_hyperfine_transition_strength_sum_is_mixing_invariant():
    nuclei = (
        NuclearSpin("A", 2),
        NuclearSpin("B", 1),
        NuclearSpin("C", 3),
    )
    uncoupled = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(nuclei=nuclei, electron=ElectronSpin(two_S=1)),
        n_values=(0, 1),
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )
    mixed = solve_spin_hyperfine_rotor(
        PARAMETERS,
        SpinHyperfineModel(
            nuclei=(
                NuclearSpin("A", 2, (2.0, -1.0, -1.0, 0.2, 0.1, -0.1)),
                NuclearSpin("B", 1, fermi_contact_MHz=3.0),
                NuclearSpin("C", 3, (1.5, -0.4, -1.1, -0.1, 0.3, 0.2)),
            ),
            electron=ElectronSpin(two_S=1, isotropic_spin_rotation_MHz=12.0),
            nuclear_spin_spin=(
                NuclearSpinSpinCoupling("A", "B", 0.4),
                NuclearSpinSpinCoupling("A", "C", -0.2),
                NuclearSpinSpinCoupling("B", "C", 0.1),
            ),
        ),
        n_values=(0, 1),
        assembly_backend="python",
        diagonalizer_backend="numpy",
    )

    sums = [
        sum(line.line_strength_D2 for line in spin_hyperfine_transitions(result, (1, 0, 0)))
        for result in (uncoupled, mixed)
    ]
    assert sums[0] == pytest.approx(sums[1], abs=5.0e-12)
