"""Core algebra for the experimental fragment-NDO model.

The zero-order electronic reference is a product of independently converged
GFN2-xTB fragments. Interfragment NDO terms are supplied separately, and
charge-transfer corrections are represented by explicit single/double
excitation records. This module does not modify or wrap the production GFN2
SCF implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np


class FragmentNDOError(ValueError):
    """Invalid fragment partition or perturbative excitation data."""


@dataclass(frozen=True)
class FragmentSpec:
    """A zero-based, fixed-electron-count fragment in a molecular atom frame."""

    identifier: str
    atom_indices: tuple[int, ...]
    charge: int = 0
    multiplicity: int = 1

    def __post_init__(self) -> None:
        indices = tuple(int(index) for index in self.atom_indices)
        if not self.identifier:
            raise FragmentNDOError("fragment identifier must not be empty")
        if not indices or len(set(indices)) != len(indices) or min(indices) < 0:
            raise FragmentNDOError("fragment atom indices must be nonempty, unique, and nonnegative")
        if int(self.multiplicity) < 1:
            raise FragmentNDOError("fragment multiplicity must be positive")
        object.__setattr__(self, "atom_indices", indices)
        object.__setattr__(self, "charge", int(self.charge))
        object.__setattr__(self, "multiplicity", int(self.multiplicity))


def fragment_specs_from_oracle(
    records: Sequence[object],
    *,
    charges: dict[str, int] | None = None,
    multiplicities: dict[str, int] | None = None,
) -> tuple[FragmentSpec, ...]:
    """Convert shared ORACLE fragment records to the zero-based model contract.

    ORACLE records use one-based atom numbering. Missing electronic states
    default to neutral singlets, while explicit record or mapping values are
    retained for ionic or open-shell fragments.
    """
    charge_overrides = {} if charges is None else dict(charges)
    multiplicity_overrides = {} if multiplicities is None else dict(multiplicities)
    result = []
    for record in records:
        identifier = str(record.identifier)
        record_charge = getattr(record, "charge", None)
        record_multiplicity = getattr(record, "multiplicity", None)
        charge = charge_overrides.get(identifier, 0 if record_charge is None else int(record_charge))
        multiplicity = multiplicity_overrides.get(
            identifier, 1 if record_multiplicity is None else int(record_multiplicity)
        )
        atoms_one_based = tuple(int(index) for index in record.atoms)
        if not atoms_one_based or min(atoms_one_based) < 1:
            raise FragmentNDOError(f"ORACLE fragment {identifier} has invalid one-based atom indices")
        result.append(
            FragmentSpec(
                identifier=identifier,
                atom_indices=tuple(index - 1 for index in atoms_one_based),
                charge=charge,
                multiplicity=multiplicity,
            )
        )
    return tuple(result)


@dataclass(frozen=True)
class FragmentXTBReference:
    """Sum of independently evaluated fragment energies and gradients."""

    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    fragment_energies_hartree: tuple[float, ...]
    fragment_orbital_states: tuple[object, ...]
    fragment_calculators: tuple[object, ...] = ()
    # Explicit localized occupied/virtual orbital centers, one (nmo, 3)
    # array per fragment, in bohr. No centers are inferred from canonical MOs.
    localized_orbital_centers_bohr: tuple[np.ndarray, ...] | None = None
    localized_orbital_transforms: tuple[np.ndarray, ...] | None = None


@dataclass(frozen=True)
class TwoLevelSolution:
    """Analytic eigenpairs of a real symmetric two-orbital Hamiltonian."""

    eigenvalues_hartree: np.ndarray
    eigenvectors: np.ndarray


NDOExcitationOrder = Literal[1, 2]


@dataclass(frozen=True)
class NDOExcitation:
    """One perturbative interfragment excitation contribution.

    ``coupling_gradient`` and ``gap_gradient`` are derivatives with respect to
    the same flattened Cartesian coordinate vector. The denominator is the
    positive excitation gap ``E_I - E_0``.
    """

    identifier: str
    order: NDOExcitationOrder
    donor_fragments: tuple[int, ...]
    acceptor_fragments: tuple[int, ...]
    coupling_hartree: float
    gap_hartree: float
    coupling_gradient: np.ndarray
    gap_gradient: np.ndarray


def short_range_damped_single_excitation(
    excitation: NDOExcitation,
    separation_bohr: float,
    separation_gradient: np.ndarray,
    range_bohr: float,
    kernel: Literal["gaussian", "ohno", "mataga_nishimoto"] = "gaussian",
) -> NDOExcitation:
    """Apply a Gaussian short-range factor to a single CT coupling.

    ``separation_gradient`` is the analytic Cartesian derivative of the
    donor--acceptor distance represented by this excitation. The returned
    record remains an ordinary mono-excitation, so the existing perturbative
    energy/gradient sum applies without a separate numerical path.
    """
    if excitation.order != 1:
        raise FragmentNDOError("short-range CT damping applies only to mono-excitations")
    distance = float(separation_bohr)
    length = float(range_bohr)
    dr = np.asarray(separation_gradient, dtype=float)
    dv = np.asarray(excitation.coupling_gradient, dtype=float)
    dg = np.asarray(excitation.gap_gradient, dtype=float)
    if (not np.isfinite(distance) or distance < 0.0
            or not np.isfinite(length) or length <= 0.0):
        raise FragmentNDOError("CT separation must be nonnegative and range must be positive")
    if dr.ndim != 1 or dv.shape != dr.shape or dg.shape != dr.shape:
        raise FragmentNDOError("CT distance, coupling, and gap gradients must conform")
    if not np.all(np.isfinite(dr)):
        raise FragmentNDOError("CT separation gradient must be finite")
    if kernel == "gaussian":
        damping = float(np.exp(-((distance / length) ** 2)))
        damping_slope = damping * (-2.0 * distance / length**2)
    elif kernel == "ohno":
        scaled_square = 1.0 + (distance / length) ** 2
        damping = float(scaled_square**-0.5)
        damping_slope = -distance / length**2 * scaled_square**-1.5
    elif kernel == "mataga_nishimoto":
        scaled = 1.0 + distance / length
        damping = float(1.0 / scaled)
        damping_slope = -1.0 / length * scaled**-2
    else:
        raise FragmentNDOError("CT damping kernel must be gaussian, ohno, or mataga_nishimoto")
    damping_gradient = damping_slope * dr
    return NDOExcitation(
        identifier=excitation.identifier,
        order=excitation.order,
        donor_fragments=excitation.donor_fragments,
        acceptor_fragments=excitation.acceptor_fragments,
        coupling_hartree=damping * excitation.coupling_hartree,
        gap_hartree=excitation.gap_hartree,
        coupling_gradient=(damping * dv + excitation.coupling_hartree * damping_gradient),
        gap_gradient=dg.copy(),
    )


@dataclass(frozen=True)
class PerturbativeCorrection:
    """Second-order correction and its Cartesian gradient, split by order."""

    single_excitation_energy_hartree: float
    double_excitation_energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    included_single_excitations: int
    included_double_excitations: int

    @property
    def energy_hartree(self) -> float:
        return self.single_excitation_energy_hartree + self.double_excitation_energy_hartree


@dataclass(frozen=True)
class FrozenNDOInteraction:
    """Interfragment NDO energy at fixed fragment electron counts."""

    identifier: str
    fragment_a: int
    fragment_b: int
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray


@dataclass(frozen=True)
class FragmentNDOEnergyGradient:
    """Assembled approximate energy and gradient, with components retained."""

    intrafragment_xtb_hartree: float
    frozen_interfragment_ndo_hartree: float
    single_ct_hartree: float
    double_excitation_hartree: float
    gradient_hartree_per_bohr: np.ndarray

    @property
    def energy_hartree(self) -> float:
        return (
            self.intrafragment_xtb_hartree
            + self.frozen_interfragment_ndo_hartree
            + self.single_ct_hartree
            + self.double_excitation_hartree
        )


def validate_partition(
    atom_count: int,
    fragments: Sequence[FragmentSpec],
    *,
    total_charge: int,
) -> None:
    """Require a unique complete atom partition and charge-conserving fragments."""
    if atom_count < 1 or not fragments:
        raise FragmentNDOError("a nonempty atom frame and fragment list are required")
    identifiers = [fragment.identifier for fragment in fragments]
    if len(set(identifiers)) != len(identifiers):
        raise FragmentNDOError("fragment identifiers must be unique")
    indices = [index for fragment in fragments for index in fragment.atom_indices]
    if any(index >= atom_count for index in indices):
        raise FragmentNDOError("fragment atom index lies outside the molecular frame")
    if sorted(indices) != list(range(atom_count)):
        raise FragmentNDOError("fragments must form a disjoint, complete atom partition")
    if sum(fragment.charge for fragment in fragments) != int(total_charge):
        raise FragmentNDOError("fragment charges must sum to the molecular charge")


def evaluate_isolated_fragment_reference(
    atoms: Sequence[str],
    coordinates_angstrom: np.ndarray,
    fragments: Sequence[FragmentSpec],
    *,
    total_charge: int = 0,
    calculator_factory: Callable[..., object] | None = None,
    localized_orbital_centers_bohr: Sequence[np.ndarray] | None = None,
    localized_orbital_transforms: Sequence[np.ndarray] | None = None,
    localize_orbitals: bool = True,
    point_charge_coordinates_angstrom: Sequence[np.ndarray] | None = None,
    point_charges_electron: Sequence[np.ndarray] | None = None,
    point_charge_coordinate_indices: Sequence[Sequence[int]] | None = None,
) -> FragmentXTBReference:
    """Evaluate the fixed-charge zeroth-order product with the shared GFN2 tool.

    This is deliberately only the sum of fragment references: no interfragment
    charge transfer or NDO interaction is included here. A calculator factory
    is injectable for tests and for later reuse of resident calculator tools.
    """
    symbols = tuple(str(atom) for atom in atoms)
    coordinates = np.asarray(coordinates_angstrom, dtype=float)
    if coordinates.shape != (len(symbols), 3) or not np.all(np.isfinite(coordinates)):
        raise FragmentNDOError("coordinates must be a finite atom_count by 3 array")
    validate_partition(len(symbols), fragments, total_charge=total_charge)
    if calculator_factory is None:
        from matrix_gfn2 import GFN2Calculator

        calculator_factory = GFN2Calculator

    if (point_charge_coordinates_angstrom is None) != (point_charges_electron is None):
        raise FragmentNDOError("embedding coordinates and charges must be provided together")
    if point_charge_coordinates_angstrom is None:
        embedding_coordinates = (None,) * len(fragments)
        embedding_charges = (None,) * len(fragments)
        embedding_indices = ((),) * len(fragments)
    else:
        embedding_coordinates = tuple(np.asarray(value, dtype=float) for value in point_charge_coordinates_angstrom)
        embedding_charges = tuple(np.asarray(value, dtype=float) for value in point_charges_electron)
        if len(embedding_coordinates) != len(fragments) or len(embedding_charges) != len(fragments):
            raise FragmentNDOError("embedding arrays must match the fragment count")
        embedding_indices = (
            tuple(() for _ in fragments) if point_charge_coordinate_indices is None
            else tuple(tuple(int(index) for index in values) for values in point_charge_coordinate_indices)
        )
        if len(embedding_indices) != len(fragments) or any(
            len(indices) != len(charges) for indices, charges in zip(embedding_indices, embedding_charges, strict=True)
        ):
            raise FragmentNDOError("embedding coordinate maps must match the fragment embedding sites")

    coordinate_count = len(symbols) + max(
        (max(indices, default=len(symbols) - 1) + 1 for indices in embedding_indices),
        default=len(symbols),
    ) - len(symbols)
    gradient = np.zeros((coordinate_count, 3), dtype=float)
    energies: list[float] = []
    orbital_states: list[object] = []
    calculators: list[object] = []
    for fragment_index, fragment in enumerate(fragments):
        indices = np.asarray(fragment.atom_indices, dtype=int)
        calculator_options = {}
        if embedding_coordinates[fragment_index] is not None:
            calculator_options = {
                "point_charge_coordinates_angstrom": embedding_coordinates[fragment_index],
                "point_charges_electron": embedding_charges[fragment_index],
            }
        calculator = calculator_factory(
            tuple(symbols[index] for index in indices),
            charge=fragment.charge,
            multiplicity=fragment.multiplicity,
            temperature_kelvin=0.0,
            **calculator_options,
        )
        result = calculator.evaluate(
            coordinates[indices], retain_orbitals=True, compute_bond_orders=False
        )
        if not bool(result.converged):
            raise FragmentNDOError(f"GFN2-xTB reference did not converge for {fragment.identifier}")
        fragment_gradient = np.asarray(result.gradient_hartree_per_bohr, dtype=float)
        if fragment_gradient.shape != (len(indices), 3) or not np.all(np.isfinite(fragment_gradient)):
            raise FragmentNDOError(f"invalid GFN2-xTB gradient for {fragment.identifier}")
        energies.append(float(result.energy_hartree))
        gradient[indices] = fragment_gradient
        if embedding_indices[fragment_index]:
            point_gradient = np.asarray(result.point_charge_gradient_hartree_per_bohr, dtype=float)
            if point_gradient.shape != (len(embedding_indices[fragment_index]), 3):
                raise FragmentNDOError(f"invalid embedding gradient for {fragment.identifier}")
            gradient[np.asarray(embedding_indices[fragment_index], dtype=int)] += point_gradient
        orbital_states.append(result.orbital_state)
        calculators.append(calculator)
    centers = None
    transforms = None
    if localized_orbital_centers_bohr is not None:
        if localized_orbital_transforms is None:
            raise FragmentNDOError("localized centers require their canonical-to-LMO transforms")
        if len(localized_orbital_centers_bohr) != len(orbital_states):
            raise FragmentNDOError("localized center arrays must match the fragment count")
        if len(localized_orbital_transforms) != len(orbital_states):
            raise FragmentNDOError("localized transforms must match the fragment count")
        checked = []
        checked_transforms = []
        for state, value, transform in zip(
            orbital_states, localized_orbital_centers_bohr,
            localized_orbital_transforms, strict=True,
        ):
            array = np.asarray(value, dtype=float)
            if array.shape != (len(state.orbital_energies_hartree), 3) or not np.all(np.isfinite(array)):
                raise FragmentNDOError("each localized-center array must have shape nmo by 3 and be finite")
            rotation = np.asarray(transform, dtype=float)
            occupations = state.alpha_occupations + state.beta_occupations
            if (rotation.shape != (state.nmo, state.nmo) or not np.all(np.isfinite(rotation))
                    or not np.allclose(rotation.T @ rotation, np.eye(state.nmo), atol=1.0e-8)
                    or not np.allclose(
                        rotation.T @ (occupations[:, None] * rotation),
                        np.diag(occupations), atol=1.0e-8,
                    )):
                raise FragmentNDOError("localized transform must be orthogonal and preserve occupations")
            checked.append(array.copy())
            checked_transforms.append(rotation.copy())
        centers = tuple(checked)
        transforms = tuple(checked_transforms)
    elif localize_orbitals and all(
        all(hasattr(state, name) for name in (
            "coefficients", "overlap", "ao_atom", "alpha_occupations", "beta_occupations",
        ))
        for state in orbital_states
    ):
        # Localize the retained converged orbitals, preserving the canonical
        # column correspondence through an explicit orthogonal transform.
        from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
        from matrix_gfn2.localized_molecular_orbitals import localize_molecular_orbitals

        center_values = []
        transform_values = []
        for fragment, state in zip(fragments, orbital_states, strict=True):
            localized = localize_molecular_orbitals(
                state.coefficients,
                state.overlap,
                state.ao_atom,
                state.alpha_occupations + state.beta_occupations,
                maximum_sweeps=12,
            )
            transform = np.asarray(state.coefficients).T @ np.asarray(state.overlap) @ localized.coefficients
            if not np.allclose(transform.T @ transform, np.eye(state.nmo), atol=1.0e-8):
                raise FragmentNDOError(
                    f"LMO transform did not preserve orthonormality for {fragment.identifier}: "
                    f"{np.max(np.abs(transform.T @ transform - np.eye(state.nmo))):.3g}"
                )
            local_coordinates = coordinates[np.asarray(fragment.atom_indices)] * ANGSTROM_TO_BOHR
            population_sums = localized.atom_populations.sum(axis=0)
            local_centers = (local_coordinates.T @ localized.atom_populations).T
            local_centers /= population_sums[:, None]
            center_values.append(local_centers)
            transform_values.append(transform)
        centers = tuple(center_values)
        transforms = tuple(transform_values)
    return FragmentXTBReference(
        energy_hartree=float(sum(energies)),
        gradient_hartree_per_bohr=gradient,
        fragment_energies_hartree=tuple(energies),
        fragment_orbital_states=tuple(orbital_states),
        fragment_calculators=tuple(calculators),
        localized_orbital_centers_bohr=centers,
        localized_orbital_transforms=transforms,
    )


def solve_two_level_block(
    energy_a_hartree: float,
    energy_b_hartree: float,
    coupling_hartree: float,
) -> TwoLevelSolution:
    """Solve a symmetric 2x2 block analytically, avoiding a numerical eigensolve."""
    a, b, coupling = map(float, (energy_a_hartree, energy_b_hartree, coupling_hartree))
    if not np.all(np.isfinite((a, b, coupling))):
        raise FragmentNDOError("two-level Hamiltonian elements must be finite")
    midpoint = 0.5 * (a + b)
    radius = float(np.hypot(0.5 * (a - b), coupling))
    values = np.asarray((midpoint - radius, midpoint + radius))
    if radius == 0.0:
        vectors = np.eye(2)
    else:
        if coupling != 0.0:
            lower = np.asarray((coupling, values[0] - a), dtype=float)
            lower /= np.linalg.norm(lower)
        elif a < b:
            lower = np.asarray((1.0, 0.0))
        else:
            lower = np.asarray((0.0, 1.0))
        vectors = np.column_stack((lower, np.asarray((-lower[1], lower[0]))))
    return TwoLevelSolution(eigenvalues_hartree=values, eigenvectors=vectors)


def evaluate_perturbative_correction(
    excitations: Sequence[NDOExcitation],
    *,
    fragment_count: int,
    coordinate_count: int,
    minimum_gap_hartree: float = 1.0e-6,
) -> PerturbativeCorrection:
    """Sum independent Rayleigh--Schrödinger second-order single/double terms.

    Single excitations must transfer an electron between distinct fragments,
    so the zeroth-order reference remains charge-localized. Small denominators
    fail explicitly instead of being silently regularized.
    """
    if fragment_count < 1 or coordinate_count < 1:
        raise FragmentNDOError("fragment_count and coordinate_count must be positive")
    if minimum_gap_hartree <= 0.0 or not np.isfinite(minimum_gap_hartree):
        raise FragmentNDOError("minimum excitation gap must be positive and finite")
    singles = doubles = 0.0
    gradient = np.zeros(coordinate_count, dtype=float)
    seen: set[str] = set()
    n_single = n_double = 0
    for excitation in excitations:
        if not excitation.identifier or excitation.identifier in seen:
            raise FragmentNDOError("excitation identifiers must be nonempty and unique")
        seen.add(excitation.identifier)
        if excitation.order not in (1, 2):
            raise FragmentNDOError("only single and double excitations are supported")
        donors = tuple(int(i) for i in excitation.donor_fragments)
        acceptors = tuple(int(i) for i in excitation.acceptor_fragments)
        if not donors or not acceptors or any(i < 0 or i >= fragment_count for i in donors + acceptors):
            raise FragmentNDOError("excitation references an unknown fragment")
        if excitation.order == 1:
            if len(donors) != 1 or len(acceptors) != 1 or donors[0] == acceptors[0]:
                raise FragmentNDOError("a single CT excitation must connect two distinct fragments")
        elif len(donors) != 2 or len(acceptors) != 2:
            raise FragmentNDOError("a double excitation must specify two donors and two acceptors")
        coupling = float(excitation.coupling_hartree)
        gap = float(excitation.gap_hartree)
        d_coupling = np.asarray(excitation.coupling_gradient, dtype=float)
        d_gap = np.asarray(excitation.gap_gradient, dtype=float)
        if not np.isfinite(coupling) or not np.isfinite(gap) or gap < minimum_gap_hartree:
            raise FragmentNDOError(f"invalid or intruder-state gap for excitation {excitation.identifier}")
        if d_coupling.shape != (coordinate_count,) or d_gap.shape != (coordinate_count,):
            raise FragmentNDOError("excitation derivative vectors have the wrong coordinate dimension")
        if not np.all(np.isfinite(d_coupling)) or not np.all(np.isfinite(d_gap)):
            raise FragmentNDOError("excitation derivative vectors must be finite")
        contribution = -(coupling * coupling) / gap
        d_contribution = -2.0 * coupling * d_coupling / gap + coupling**2 * d_gap / gap**2
        gradient += d_contribution
        if excitation.order == 1:
            singles += contribution
            n_single += 1
        else:
            doubles += contribution
            n_double += 1
    return PerturbativeCorrection(
        single_excitation_energy_hartree=singles,
        double_excitation_energy_hartree=doubles,
        gradient_hartree_per_bohr=gradient,
        included_single_excitations=n_single,
        included_double_excitations=n_double,
    )


def assemble_fragment_ndo_energy_gradient(
    reference: FragmentXTBReference,
    frozen_interactions: Sequence[FrozenNDOInteraction],
    correction: PerturbativeCorrection,
    *,
    fragment_count: int,
) -> FragmentNDOEnergyGradient:
    """Assemble xTB fragment references, frozen NDO terms, and CT corrections."""
    coordinate_shape = reference.gradient_hartree_per_bohr.shape
    if len(coordinate_shape) != 2 or coordinate_shape[1] != 3:
        raise FragmentNDOError("fragment reference gradient must have shape atom_count by 3")
    if correction.gradient_hartree_per_bohr.shape != (reference.gradient_hartree_per_bohr.size,):
        raise FragmentNDOError("perturbative gradient does not match the molecular coordinate frame")
    gradient = reference.gradient_hartree_per_bohr.copy()
    frozen_energy = 0.0
    seen: set[str] = set()
    for interaction in frozen_interactions:
        if not interaction.identifier or interaction.identifier in seen:
            raise FragmentNDOError("frozen NDO interaction identifiers must be nonempty and unique")
        seen.add(interaction.identifier)
        if not (0 <= interaction.fragment_a < fragment_count
                and 0 <= interaction.fragment_b < fragment_count
                and interaction.fragment_a != interaction.fragment_b):
            raise FragmentNDOError("frozen NDO terms must connect two distinct known fragments")
        value = float(interaction.energy_hartree)
        derivative = np.asarray(interaction.gradient_hartree_per_bohr, dtype=float)
        if not np.isfinite(value) or derivative.shape != coordinate_shape or not np.all(np.isfinite(derivative)):
            raise FragmentNDOError("frozen NDO term has invalid energy or gradient")
        frozen_energy += value
        gradient += derivative
    gradient += correction.gradient_hartree_per_bohr.reshape(coordinate_shape)
    return FragmentNDOEnergyGradient(
        intrafragment_xtb_hartree=reference.energy_hartree,
        frozen_interfragment_ndo_hartree=frozen_energy,
        single_ct_hartree=correction.single_excitation_energy_hartree,
        double_excitation_hartree=correction.double_excitation_energy_hartree,
        gradient_hartree_per_bohr=gradient,
    )
