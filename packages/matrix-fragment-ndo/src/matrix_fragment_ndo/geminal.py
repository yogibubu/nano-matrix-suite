"""Localized second-order geminal channels with analytic Cartesian response."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import FragmentNDOError, NDOExcitation


@dataclass(frozen=True)
class LocalizedTransition:
    """One localized occupied-to-virtual transition.

    Intra-bond channels supply the nuclear bond distance and its Cartesian
    derivative. Other channels use the occupied/virtual orbital centroids.
    """

    identifier: str
    source_fragment: int
    target_fragment: int
    occupied_orbital: int
    virtual_orbital: int
    occupied_energy_hartree: float
    virtual_energy_hartree: float
    occupied_energy_gradient_hartree_per_bohr: np.ndarray
    virtual_energy_gradient_hartree_per_bohr: np.ndarray
    occupied_center_bohr: np.ndarray
    virtual_center_bohr: np.ndarray
    occupied_center_gradient_per_bohr: np.ndarray
    virtual_center_gradient_per_bohr: np.ndarray
    bond_distance_bohr: float | None = None
    bond_distance_gradient_per_bohr: np.ndarray | None = None


@dataclass(frozen=True)
class GeminalKernelParameters:
    """Parameters for a product of two exponentially localized transitions.

    ``amplitude_hartree`` is the coupling at ``reference_distance_bohr`` for
    each transition. ``decay_per_bohr`` controls the radial decay. ``cutoff``
    is the radius at which each transition contribution vanishes;
    ``switching_width_bohr`` sets the preceding quintic switching interval.
    """

    amplitude_hartree: float
    decay_per_bohr: float
    reference_distance_bohr: float
    cutoff_bohr: float
    switching_width_bohr: float = 1.0


def bond_distance_and_derivative(
    coordinates_bohr: np.ndarray,
    atom_a: int,
    atom_b: int,
) -> tuple[float, np.ndarray]:
    """Return one nuclear bond distance and its flattened Cartesian gradient."""
    coordinates = np.asarray(coordinates_bohr, dtype=float)
    left, right = int(atom_a), int(atom_b)
    if (coordinates.ndim != 2 or coordinates.shape[1] != 3
            or not np.all(np.isfinite(coordinates)) or left == right
            or min(left, right) < 0 or max(left, right) >= len(coordinates)):
        raise FragmentNDOError("bond geometry or atom indices are invalid")
    delta = coordinates[left] - coordinates[right]
    distance = float(np.linalg.norm(delta))
    if distance <= 1.0e-12:
        raise FragmentNDOError("bond atoms cannot coincide")
    gradient = np.zeros_like(coordinates)
    gradient[left] = delta / distance
    gradient[right] = -delta / distance
    return distance, gradient.ravel()


def _transition_distance_and_gradient(
    transition: LocalizedTransition,
    coordinate_count: int,
) -> tuple[float, np.ndarray]:
    if (transition.bond_distance_bohr is None) != (
        transition.bond_distance_gradient_per_bohr is None
    ):
        raise FragmentNDOError("bond distance and bond derivative must be supplied together")
    if transition.bond_distance_bohr is not None:
        distance = float(transition.bond_distance_bohr)
        gradient = np.asarray(transition.bond_distance_gradient_per_bohr, dtype=float)
        if (not np.isfinite(distance) or distance <= 1.0e-12
                or gradient.shape != (coordinate_count,) or not np.all(np.isfinite(gradient))):
            raise FragmentNDOError("bond distance or derivative is invalid")
        return distance, gradient
    occupied_center = np.asarray(transition.occupied_center_bohr, dtype=float)
    virtual_center = np.asarray(transition.virtual_center_bohr, dtype=float)
    occupied_center_gradient = np.asarray(
        transition.occupied_center_gradient_per_bohr, dtype=float
    )
    virtual_center_gradient = np.asarray(
        transition.virtual_center_gradient_per_bohr, dtype=float
    )
    if occupied_center.shape != (3,) or virtual_center.shape != (3,):
        raise FragmentNDOError("localized orbital centers must be three-vectors")
    if (occupied_center_gradient.shape != (3, coordinate_count)
            or virtual_center_gradient.shape != (3, coordinate_count)):
        raise FragmentNDOError("localized center response has the wrong coordinate dimension")
    delta = occupied_center - virtual_center
    distance = float(np.linalg.norm(delta))
    if distance <= 1.0e-12:
        raise FragmentNDOError("geminal transition orbital centers cannot coincide")
    gradient = (delta / distance) @ (
        occupied_center_gradient - virtual_center_gradient
    )
    return distance, gradient


def localized_geminal_excitation(
    identifier: str,
    first: LocalizedTransition,
    second: LocalizedTransition,
    parameters: GeminalKernelParameters,
) -> NDOExcitation | None:
    """Build one double-excitation channel from two localized transitions.

    The coupling is

    ``K = A exp[-beta (R1 + R2 - 2 R0)] S(R1) S(R2)``

    and the excitation gap is the sum of the two occupied-to-virtual gaps.
    ``None`` means that a transition is outside the explicitly configured
    spatial cutoff. The resulting ``NDOExcitation`` is consumed by the common
    second-order energy and analytic-gradient evaluator.
    """
    if not identifier:
        raise FragmentNDOError("geminal excitation identifier must be nonempty")
    amplitude = float(parameters.amplitude_hartree)
    decay = float(parameters.decay_per_bohr)
    reference = float(parameters.reference_distance_bohr)
    cutoff = float(parameters.cutoff_bohr)
    switch_width = float(parameters.switching_width_bohr)
    if (not np.all(np.isfinite((amplitude, decay, reference, cutoff, switch_width)))
            or decay < 0.0 or reference < 0.0
            or cutoff <= 0.0 or switch_width <= 0.0 or switch_width > cutoff):
        raise FragmentNDOError("geminal kernel parameters are invalid")

    transition_pair = (first, second)
    dimensions = []
    gaps = []
    gap_gradients = []
    distances = []
    distance_gradients = []
    for transition in transition_pair:
        occupied_gradient = np.asarray(
            transition.occupied_energy_gradient_hartree_per_bohr, dtype=float
        )
        virtual_gradient = np.asarray(
            transition.virtual_energy_gradient_hartree_per_bohr, dtype=float
        )
        if occupied_gradient.ndim != 1 or virtual_gradient.shape != occupied_gradient.shape:
            raise FragmentNDOError("localized orbital energy responses must be conforming vectors")
        dimensions.append(occupied_gradient.size)
        occupied_energy = float(transition.occupied_energy_hartree)
        virtual_energy = float(transition.virtual_energy_hartree)
        gap = virtual_energy - occupied_energy
        if not np.isfinite(gap) or gap <= 1.0e-6:
            raise FragmentNDOError("geminal transition has a nonpositive or intruder-state gap")
        gaps.append(gap)
        gap_gradients.append(virtual_gradient - occupied_gradient)
        distance, distance_gradient = _transition_distance_and_gradient(
            transition, occupied_gradient.size
        )
        distances.append(distance)
        distance_gradients.append(distance_gradient)
    if dimensions[0] != dimensions[1]:
        raise FragmentNDOError("geminal transition responses use different coordinate frames")
    if max(distances) >= cutoff:
        return None

    radial_values = []
    radial_gradients = []
    switch_start = cutoff - switch_width
    for distance in distances:
        exponential = float(np.exp(-decay * (distance - reference)))
        if distance <= switch_start:
            switch, switch_derivative = 1.0, 0.0
        else:
            fraction = (distance - switch_start) / switch_width
            fraction2 = fraction * fraction
            fraction3 = fraction2 * fraction
            fraction4 = fraction3 * fraction
            fraction5 = fraction4 * fraction
            switch = 1.0 - 10.0 * fraction3 + 15.0 * fraction4 - 6.0 * fraction5
            switch_derivative = (
                -30.0 * fraction2 + 60.0 * fraction3 - 30.0 * fraction4
            ) / switch_width
        radial_values.append(exponential * switch)
        radial_gradients.append(
            exponential * (-decay * switch + switch_derivative)
        )
    coupling = amplitude * radial_values[0] * radial_values[1]
    coupling_gradient = amplitude * (
        radial_gradients[0] * radial_values[1] * distance_gradients[0]
        + radial_values[0] * radial_gradients[1] * distance_gradients[1]
    )
    gap = float(sum(gaps))
    gap_gradient = gap_gradients[0] + gap_gradients[1]
    donor_fragments = (int(first.source_fragment), int(second.source_fragment))
    acceptor_fragments = (int(first.target_fragment), int(second.target_fragment))
    return NDOExcitation(
        identifier=identifier,
        order=2,
        donor_fragments=donor_fragments,
        acceptor_fragments=acceptor_fragments,
        coupling_hartree=coupling,
        gap_hartree=gap,
        coupling_gradient=coupling_gradient,
        gap_gradient=gap_gradient,
    )
