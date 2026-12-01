from __future__ import annotations

import numpy as np
import pytest

from matrix_fragment_ndo import (
    FragmentNDOError,
    GeminalKernelParameters,
    LocalizedTransition,
    bond_distance_and_derivative,
    evaluate_perturbative_correction,
    localized_geminal_excitation,
)


def _transition(
    identifier: str,
    source_fragment: int,
    target_fragment: int,
    occupied_energy: float,
    virtual_energy: float,
    occupied_center: float,
    virtual_center: float,
    displacement: float,
) -> LocalizedTransition:
    return LocalizedTransition(
        identifier=identifier,
        source_fragment=source_fragment,
        target_fragment=target_fragment,
        occupied_orbital=0,
        virtual_orbital=1,
        occupied_energy_hartree=occupied_energy + 0.01 * displacement,
        virtual_energy_hartree=virtual_energy - 0.02 * displacement,
        occupied_energy_gradient_hartree_per_bohr=np.asarray((0.01,)),
        virtual_energy_gradient_hartree_per_bohr=np.asarray((-0.02,)),
        occupied_center_bohr=np.asarray((occupied_center, 0.0, 0.0)),
        virtual_center_bohr=np.asarray((virtual_center, 0.0, 0.0)),
        occupied_center_gradient_per_bohr=np.zeros((3, 1)),
        virtual_center_gradient_per_bohr=np.asarray(((1.0,), (0.0,), (0.0,))),
    )


def test_localized_geminal_coupling_gradient_matches_finite_difference() -> None:
    parameters = GeminalKernelParameters(
        amplitude_hartree=0.08,
        decay_per_bohr=0.7,
        reference_distance_bohr=1.0,
        cutoff_bohr=4.0,
    )

    def correction(displacement: float):
        first = _transition("t1", 0, 1, -0.8, 0.2, 0.0, 1.0 + displacement, displacement)
        second = _transition("t2", 1, 0, -0.6, 0.4, 0.0, 1.5 + displacement, displacement)
        excitation = localized_geminal_excitation("g12", first, second, parameters)
        assert excitation is not None
        return evaluate_perturbative_correction(
            (excitation,), fragment_count=2, coordinate_count=1
        )

    central = correction(0.0)
    step = 1.0e-5
    finite_difference = (correction(step).energy_hartree - correction(-step).energy_hartree) / (2 * step)
    assert central.included_double_excitations == 1
    assert central.gradient_hartree_per_bohr[0] == pytest.approx(
        finite_difference, abs=2.0e-10, rel=2.0e-8
    )


def test_localized_geminal_cutoff_and_identifier_validation() -> None:
    parameters = GeminalKernelParameters(0.08, 0.7, 1.0, 1.2)
    first = _transition("t1", 0, 1, -0.8, 0.2, 0.0, 1.0, 0.0)
    second = _transition("t2", 1, 0, -0.6, 0.4, 0.0, 1.5, 0.0)
    assert localized_geminal_excitation("g12", first, second, parameters) is None
    with pytest.raises(FragmentNDOError, match="identifier"):
        localized_geminal_excitation("", first, second, parameters)


def test_localized_geminal_accepts_intrafragment_and_neighbor_channels() -> None:
    parameters = GeminalKernelParameters(0.08, 0.7, 1.0, 4.0)
    local_a = _transition("local-a", 0, 0, -0.8, 0.2, 0.0, 1.0, 0.0)
    local_b = _transition("local-b", 0, 0, -0.6, 0.4, 0.0, 1.5, 0.0)
    neighbor = _transition("neighbor", 1, 1, -0.6, 0.4, 0.0, 1.5, 0.0)
    local = localized_geminal_excitation("intra", local_a, local_b, parameters)
    inter = localized_geminal_excitation("inter", local_a, neighbor, parameters)
    assert local is not None and local.donor_fragments == (0, 0)
    assert inter is not None and inter.donor_fragments == (0, 1)


def test_localized_geminal_smooth_cutoff_has_analytic_gradient() -> None:
    parameters = GeminalKernelParameters(
        amplitude_hartree=0.08,
        decay_per_bohr=0.7,
        reference_distance_bohr=1.0,
        cutoff_bohr=4.0,
        switching_width_bohr=1.0,
    )

    def energy(displacement: float):
        first = _transition("t1", 0, 1, -0.8, 0.2, 0.0, 3.4 + displacement, displacement)
        second = _transition("t2", 1, 0, -0.6, 0.4, 0.0, 2.8 + displacement, displacement)
        excitation = localized_geminal_excitation("g12", first, second, parameters)
        assert excitation is not None
        return evaluate_perturbative_correction(
            (excitation,), fragment_count=2, coordinate_count=1
        )

    central = energy(0.0)
    step = 1.0e-6
    finite_difference = (energy(step).energy_hartree - energy(-step).energy_hartree) / (2 * step)
    assert central.gradient_hartree_per_bohr[0] == pytest.approx(
        finite_difference, abs=2.0e-10, rel=2.0e-8
    )


def test_intrabond_geminal_uses_nuclear_distance_with_coincident_orbital_centers() -> None:
    parameters = GeminalKernelParameters(0.08, 0.7, 1.4, 4.0)

    def correction(displacement: float):
        coordinates = np.asarray(((0.0, 0.0, 0.0), (1.4 + displacement, 0.0, 0.0)))
        distance, derivative = bond_distance_and_derivative(coordinates, 0, 1)
        transition = LocalizedTransition(
            identifier="H-H-bond-to-antibond",
            source_fragment=0,
            target_fragment=0,
            occupied_orbital=0,
            virtual_orbital=1,
            occupied_energy_hartree=-0.7,
            virtual_energy_hartree=0.3,
            occupied_energy_gradient_hartree_per_bohr=np.zeros(6),
            virtual_energy_gradient_hartree_per_bohr=np.zeros(6),
            occupied_center_bohr=np.asarray((0.7, 0.0, 0.0)),
            virtual_center_bohr=np.asarray((0.7, 0.0, 0.0)),
            occupied_center_gradient_per_bohr=np.zeros((3, 6)),
            virtual_center_gradient_per_bohr=np.zeros((3, 6)),
            bond_distance_bohr=distance,
            bond_distance_gradient_per_bohr=derivative,
        )
        excitation = localized_geminal_excitation(
            "H-H-geminal", transition, transition, parameters
        )
        assert excitation is not None
        return evaluate_perturbative_correction(
            (excitation,), fragment_count=1, coordinate_count=6
        )

    central = correction(0.0)
    step = 1.0e-5
    finite_difference = (
        correction(step).energy_hartree - correction(-step).energy_hartree
    ) / (2 * step)
    assert central.gradient_hartree_per_bohr[3] == pytest.approx(
        finite_difference, abs=2.0e-10, rel=2.0e-8
    )
