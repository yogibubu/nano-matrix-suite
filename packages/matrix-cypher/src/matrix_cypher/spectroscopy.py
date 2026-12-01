"""Cluster-centred perturbative spectroscopy for CYTHER ensembles.

The reference calculation belongs to one real representative frame (normally
the medoid) of each cluster.  Every other member is treated through the
difference between its solute--environment interaction and that of the
reference frame,

    E_i(R) = E_c(R) + W_i(R) - W_c(R).

No numerical coordinate differentiation is performed here.  Interaction
models must return their analytic energy, Cartesian gradient and Cartesian
Hessian.  This makes the orchestration independent of the electronic backend
and permits fixed-charge, ZAFF, PMM and variational polarizable models to share
the same CYTHER workflow.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Protocol, Sequence, runtime_checkable

import numpy as np
from scipy.special import erf


@dataclass(frozen=True)
class PointChargeEnvironment:
    """Environment sites in the Cartesian frame of the aligned solute."""

    coordinates_bohr: np.ndarray
    charges_e: np.ndarray
    gaussian_widths_bohr: np.ndarray | None = None
    label: str = ""

    def __post_init__(self) -> None:
        coordinates = np.asarray(self.coordinates_bohr, dtype=float)
        charges = np.asarray(self.charges_e, dtype=float).reshape(-1)
        widths = (
            None
            if self.gaussian_widths_bohr is None
            else np.asarray(self.gaussian_widths_bohr, dtype=float).reshape(-1)
        )
        if coordinates.shape != (len(charges), 3):
            raise ValueError("environment coordinates must have shape (nsites, 3)")
        if np.any(~np.isfinite(coordinates)) or np.any(~np.isfinite(charges)):
            raise ValueError("environment contains non-finite values")
        if widths is not None and (
            widths.shape != charges.shape
            or np.any(~np.isfinite(widths))
            or np.any(widths <= 0.0)
        ):
            raise ValueError("environment Gaussian widths must be finite and positive")
        object.__setattr__(self, "coordinates_bohr", coordinates.copy())
        object.__setattr__(self, "charges_e", charges.copy())
        object.__setattr__(
            self,
            "gaussian_widths_bohr",
            None if widths is None else widths.copy(),
        )
        object.__setattr__(self, "label", str(self.label))


@dataclass(frozen=True)
class InteractionJet:
    """Value and first two analytic solute-coordinate derivatives of ``W``."""

    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    hessian_hartree_per_bohr2: np.ndarray
    dipole_jacobian_au_per_bohr: np.ndarray | None = None
    model: str = ""

    def __post_init__(self) -> None:
        gradient = np.asarray(self.gradient_hartree_per_bohr, dtype=float).reshape(-1)
        hessian = np.asarray(self.hessian_hartree_per_bohr2, dtype=float)
        dipole = (
            None
            if self.dipole_jacobian_au_per_bohr is None
            else np.asarray(self.dipole_jacobian_au_per_bohr, dtype=float)
        )
        if hessian.shape != (len(gradient), len(gradient)):
            raise ValueError("interaction Hessian and gradient dimensions differ")
        if not np.allclose(hessian, hessian.T, rtol=1.0e-9, atol=1.0e-11):
            raise ValueError("interaction Hessian must be symmetric")
        if dipole is not None and dipole.shape != (3, len(gradient)):
            raise ValueError("dipole Jacobian must have shape (3, 3*natoms)")
        arrays = (gradient, hessian) if dipole is None else (gradient, hessian, dipole)
        if not np.isfinite(self.energy_hartree) or any(
            np.any(~np.isfinite(values)) for values in arrays
        ):
            raise ValueError("interaction jet contains non-finite values")
        object.__setattr__(self, "energy_hartree", float(self.energy_hartree))
        object.__setattr__(self, "gradient_hartree_per_bohr", gradient.copy())
        object.__setattr__(
            self,
            "hessian_hartree_per_bohr2",
            0.5 * (hessian + hessian.T),
        )
        object.__setattr__(
            self,
            "dipole_jacobian_au_per_bohr",
            None if dipole is None else dipole.copy(),
        )


@runtime_checkable
class AnalyticInteractionModel(Protocol):
    """Analytic contract implemented by electrostatic/polarizable engines."""

    @property
    def name(self) -> str: ...

    def evaluate(
        self,
        solute_coordinates_bohr: np.ndarray,
        environment: PointChargeEnvironment,
        *,
        derivative_order: int = 2,
    ) -> InteractionJet: ...


@dataclass(frozen=True)
class FixedChargeElectrostaticModel:
    """Exact point-charge baseline for the differential interaction.

    This model is useful for force fields with atom-centred, geometry-independent
    solute charges.  Electronic relaxation is deliberately *not* implied.  PMM,
    ZAFF charge response or another variational model can implement the same
    :class:`AnalyticInteractionModel` protocol without changing the workflow.
    """

    solute_charges_e: np.ndarray
    minimum_distance_bohr: float = 1.0e-6
    name: str = "fixed-charge-electrostatic"

    def __post_init__(self) -> None:
        charges = np.asarray(self.solute_charges_e, dtype=float).reshape(-1)
        if len(charges) == 0 or np.any(~np.isfinite(charges)):
            raise ValueError("solute charges must be a finite non-empty vector")
        if not np.isfinite(self.minimum_distance_bohr) or self.minimum_distance_bohr <= 0.0:
            raise ValueError("minimum electrostatic distance must be positive")
        object.__setattr__(self, "solute_charges_e", charges.copy())

    def evaluate(
        self,
        solute_coordinates_bohr: np.ndarray,
        environment: PointChargeEnvironment,
        *,
        derivative_order: int = 2,
    ) -> InteractionJet:
        if derivative_order not in {0, 1, 2}:
            raise ValueError("derivative_order must be 0, 1 or 2")
        coordinates = np.asarray(solute_coordinates_bohr, dtype=float)
        if coordinates.shape != (len(self.solute_charges_e), 3):
            raise ValueError("solute coordinates and fixed charges differ in size")
        dimension = 3 * len(coordinates)
        gradient = np.zeros(dimension, dtype=float)
        hessian = np.zeros((dimension, dimension), dtype=float)
        energy = 0.0
        identity = np.eye(3)
        for atom, (position, solute_charge) in enumerate(
            zip(coordinates, self.solute_charges_e, strict=True)
        ):
            displacement = position[None, :] - environment.coordinates_bohr
            distance2 = np.einsum("ij,ij->i", displacement, displacement)
            if np.any(distance2 <= self.minimum_distance_bohr**2):
                raise ValueError("solute and environment charge sites overlap")
            inverse_distance = 1.0 / np.sqrt(distance2)
            pair_charge = solute_charge * environment.charges_e
            energy += float(pair_charge @ inverse_distance)
            block = slice(3 * atom, 3 * atom + 3)
            if derivative_order >= 1:
                inverse_distance3 = inverse_distance**3
                gradient[block] -= np.einsum(
                    "i,ij->j", pair_charge * inverse_distance3, displacement
                )
            if derivative_order >= 2:
                inverse_distance5 = inverse_distance**5
                radial = np.einsum(
                    "i,ij,ik->jk",
                    3.0 * pair_charge * inverse_distance5,
                    displacement,
                    displacement,
                )
                isotropic = float(pair_charge @ inverse_distance3) * identity
                hessian[block, block] += radial - isotropic
        return InteractionJet(
            energy_hartree=energy,
            gradient_hartree_per_bohr=gradient,
            hessian_hartree_per_bohr2=hessian,
            model=self.name,
        )


@dataclass(frozen=True)
class GaussianChargeElectrostaticModel:
    """Topology-free Gaussian charge penetration with analytic E/G/H."""

    solute_charges_e: np.ndarray
    solute_gaussian_widths_bohr: np.ndarray
    minimum_distance_bohr: float = 1.0e-8
    name: str = "gaussian-charge-electrostatic"

    def __post_init__(self) -> None:
        charges = np.asarray(self.solute_charges_e, dtype=float).reshape(-1)
        widths = np.asarray(self.solute_gaussian_widths_bohr, dtype=float).reshape(-1)
        if (
            len(charges) == 0
            or widths.shape != charges.shape
            or np.any(~np.isfinite(charges))
            or np.any(~np.isfinite(widths))
            or np.any(widths <= 0.0)
        ):
            raise ValueError("solute Gaussian charges and widths are invalid")
        if not np.isfinite(self.minimum_distance_bohr) or self.minimum_distance_bohr <= 0.0:
            raise ValueError("minimum Gaussian distance must be positive")
        object.__setattr__(self, "solute_charges_e", charges.copy())
        object.__setattr__(self, "solute_gaussian_widths_bohr", widths.copy())

    def evaluate(
        self,
        solute_coordinates_bohr: np.ndarray,
        environment: PointChargeEnvironment,
        *,
        derivative_order: int = 2,
    ) -> InteractionJet:
        if derivative_order not in {0, 1, 2}:
            raise ValueError("derivative_order must be 0, 1 or 2")
        if environment.gaussian_widths_bohr is None:
            raise ValueError("Gaussian environment widths are required")
        coordinates = np.asarray(solute_coordinates_bohr, dtype=float)
        if coordinates.shape != (len(self.solute_charges_e), 3):
            raise ValueError("solute coordinates and Gaussian charges differ in size")
        dimension = 3 * len(coordinates)
        gradient = np.zeros(dimension, dtype=float)
        hessian = np.zeros((dimension, dimension), dtype=float)
        energy = 0.0
        identity = np.eye(3)
        root_pi = np.sqrt(np.pi)
        for atom, (position, solute_charge, solute_width) in enumerate(
            zip(
                coordinates,
                self.solute_charges_e,
                self.solute_gaussian_widths_bohr,
                strict=True,
            )
        ):
            displacement = position[None, :] - environment.coordinates_bohr
            distance2 = np.einsum("ij,ij->i", displacement, displacement)
            if np.any(distance2 <= self.minimum_distance_bohr**2):
                raise ValueError("solute and environment Gaussian sites overlap")
            distance = np.sqrt(distance2)
            beta = 1.0 / np.sqrt(
                2.0
                * (
                    solute_width**2
                    + environment.gaussian_widths_bohr**2
                )
            )
            argument = beta * distance
            exponential = np.exp(-(argument**2))
            error_function = erf(argument)
            pair_charge = solute_charge * environment.charges_e
            radial_value = error_function / distance
            radial_first = (
                2.0 * beta * exponential / (root_pi * distance)
                - error_function / distance2
            )
            radial_second = (
                -4.0 * beta**3 * exponential / root_pi
                - 4.0 * beta * exponential / (root_pi * distance2)
                + 2.0 * error_function / distance**3
            )
            energy += float(pair_charge @ radial_value)
            block = slice(3 * atom, 3 * atom + 3)
            if derivative_order >= 1:
                unit = displacement / distance[:, None]
                gradient[block] += np.einsum(
                    "i,ij->j", pair_charge * radial_first, unit
                )
            if derivative_order >= 2:
                unit = displacement / distance[:, None]
                anisotropic = np.einsum(
                    "i,ij,ik->jk",
                    pair_charge * (radial_second - radial_first / distance),
                    unit,
                    unit,
                )
                isotropic = float(pair_charge @ (radial_first / distance)) * identity
                hessian[block, block] += anisotropic + isotropic
        return InteractionJet(
            energy_hartree=energy,
            gradient_hartree_per_bohr=gradient,
            hessian_hartree_per_bohr2=hessian,
            model=self.name,
        )


@dataclass(frozen=True)
class ClusterIRReference:
    """QM reference data for one real CYTHER cluster representative."""

    cluster_id: int | str
    representative_frame_index: int
    atomic_numbers: np.ndarray
    coordinates_bohr: np.ndarray
    masses_amu: np.ndarray
    cartesian_hessian_hartree_per_bohr2: np.ndarray
    environment: PointChargeEnvironment
    energy_hartree: float | None = None
    dipole_jacobian_au_per_bohr: np.ndarray | None = None
    source: str = ""
    provenance: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        numbers = np.asarray(self.atomic_numbers, dtype=int).reshape(-1)
        coordinates = np.asarray(self.coordinates_bohr, dtype=float)
        masses = np.asarray(self.masses_amu, dtype=float).reshape(-1)
        hessian = np.asarray(self.cartesian_hessian_hartree_per_bohr2, dtype=float)
        dipole = (
            None
            if self.dipole_jacobian_au_per_bohr is None
            else np.asarray(self.dipole_jacobian_au_per_bohr, dtype=float)
        )
        dimension = 3 * len(numbers)
        if (
            len(numbers) == 0
            or np.any(numbers <= 0)
            or coordinates.shape != (len(numbers), 3)
            or masses.shape != (len(numbers),)
            or np.any(masses <= 0.0)
            or hessian.shape != (dimension, dimension)
        ):
            raise ValueError("invalid cluster IR reference dimensions")
        if not np.allclose(hessian, hessian.T, rtol=1.0e-8, atol=1.0e-10):
            raise ValueError("reference Cartesian Hessian must be symmetric")
        if dipole is not None and dipole.shape != (3, dimension):
            raise ValueError("reference dipole Jacobian must have shape (3, 3*natoms)")
        if self.energy_hartree is not None and not np.isfinite(self.energy_hartree):
            raise ValueError("reference energy must be finite")
        object.__setattr__(self, "atomic_numbers", numbers.copy())
        object.__setattr__(self, "coordinates_bohr", coordinates.copy())
        object.__setattr__(self, "masses_amu", masses.copy())
        object.__setattr__(
            self,
            "cartesian_hessian_hartree_per_bohr2",
            0.5 * (hessian + hessian.T),
        )
        object.__setattr__(
            self,
            "dipole_jacobian_au_per_bohr",
            None if dipole is None else dipole.copy(),
        )
        object.__setattr__(self, "representative_frame_index", int(self.representative_frame_index))
        object.__setattr__(self, "source", str(self.source))
        object.__setattr__(self, "provenance", dict(self.provenance or {}))


@dataclass(frozen=True)
class ClusterIRFrameResult:
    """Differential harmonic result for one member of a cluster."""

    cluster_id: int | str
    frame_index: int
    reference_frame_index: int
    delta_interaction_energy_hartree: float
    energy_hartree: float | None
    delta_gradient_hartree_per_bohr: np.ndarray
    cartesian_hessian_hartree_per_bohr2: np.ndarray
    frequencies_cm: np.ndarray
    mass_weighted_modes: np.ndarray
    dipole_derivatives_au: np.ndarray | None
    ir_strengths_au2: np.ndarray | None
    interaction_model: str


@dataclass(frozen=True)
class ModeDisplacedHessianSet:
    """ZAFF Hessian differences along final composite normal coordinates.

    The displacement coordinate has units ``bohr*sqrt(amu)``.  Consequently,
    ``first_derivatives`` and ``second_derivatives`` are derivatives of the
    Cartesian Hessian with respect to that mass-weighted coordinate.
    """

    mode_indices: np.ndarray
    steps_mass_weighted_bohr_sqrt_amu: np.ndarray
    cartesian_directions_per_sqrt_amu: np.ndarray
    reference_hessian_hartree_per_bohr2: np.ndarray
    first_derivatives: np.ndarray
    second_derivatives: np.ndarray
    model: str = "ZAFF"

    def __post_init__(self) -> None:
        indices = np.asarray(self.mode_indices, dtype=int).reshape(-1)
        steps = np.asarray(
            self.steps_mass_weighted_bohr_sqrt_amu, dtype=float
        ).reshape(-1)
        directions = np.asarray(self.cartesian_directions_per_sqrt_amu, dtype=float)
        reference = np.asarray(
            self.reference_hessian_hartree_per_bohr2, dtype=float
        )
        first = np.asarray(self.first_derivatives, dtype=float)
        second = np.asarray(self.second_derivatives, dtype=float)
        dimension = reference.shape[0]
        expected = (len(indices), dimension, dimension)
        if (
            reference.shape != (dimension, dimension)
            or directions.shape != (len(indices), dimension)
            or first.shape != expected
            or second.shape != expected
            or len(steps) != len(indices)
            or np.any(indices < 0)
            or np.any(steps <= 0.0)
        ):
            raise ValueError("invalid mode-displaced Hessian dimensions")
        arrays = (steps, directions, reference, first, second)
        if any(np.any(~np.isfinite(values)) for values in arrays):
            raise ValueError("mode-displaced Hessian data contain non-finite values")
        if not np.allclose(reference, reference.T, rtol=1.0e-9, atol=1.0e-11):
            raise ValueError("reference Hessian must be symmetric")
        object.__setattr__(self, "mode_indices", indices.copy())
        object.__setattr__(
            self, "steps_mass_weighted_bohr_sqrt_amu", steps.copy()
        )
        object.__setattr__(
            self, "cartesian_directions_per_sqrt_amu", directions.copy()
        )
        object.__setattr__(self, "reference_hessian_hartree_per_bohr2", reference.copy())
        object.__setattr__(self, "first_derivatives", first.copy())
        object.__setattr__(self, "second_derivatives", second.copy())
        object.__setattr__(self, "model", str(self.model))


def assemble_multilevel_harmonic_hessian(
    isolated_high_hessian: np.ndarray,
    isolated_low_hessian: np.ndarray,
    medoid_low_hessian: np.ndarray,
    member_minus_medoid_hessian: np.ndarray,
) -> np.ndarray:
    """Assemble ``Kiso(H) + [Kmedoid(L)-Kiso(L)] + DeltaK(PMM)``.

    Inputs must already share atom order, units, origin and Cartesian
    orientation.  Keeping alignment outside this small function makes an
    otherwise dangerous frame transformation explicit in provenance.
    """

    terms = tuple(
        np.asarray(value, dtype=float)
        for value in (
            isolated_high_hessian,
            isolated_low_hessian,
            medoid_low_hessian,
            member_minus_medoid_hessian,
        )
    )
    shape = terms[0].shape
    if len(shape) != 2 or shape[0] != shape[1] or any(term.shape != shape for term in terms):
        raise ValueError("all multilevel Hessians must be square and have equal dimensions")
    if any(np.any(~np.isfinite(term)) for term in terms):
        raise ValueError("multilevel Hessians contain non-finite values")
    result = terms[0] + (terms[2] - terms[1]) + terms[3]
    return 0.5 * (result + result.T)


def zaff_hessian_differences_along_modes(
    coordinates_bohr: np.ndarray,
    masses_amu: np.ndarray,
    mass_weighted_modes: np.ndarray,
    hessian_evaluator: Callable[[np.ndarray], np.ndarray],
    *,
    steps_mass_weighted_bohr_sqrt_amu: float | Sequence[float],
    mode_indices: Sequence[int] | None = None,
    model: str = "ZAFF",
) -> ModeDisplacedHessianSet:
    """Differentiate analytic ZAFF Hessians along composite normal modes.

    This is the semi-analytic quartic-force-field contract: the evaluator must
    return an analytic Cartesian Hessian, while centered differences are taken
    only between Hessians at ``+h`` and ``-h`` mode displacements.  The modes
    must come from the already assembled composite harmonic Hessian.
    """

    coordinates = np.asarray(coordinates_bohr, dtype=float)
    masses = np.asarray(masses_amu, dtype=float).reshape(-1)
    modes = np.asarray(mass_weighted_modes, dtype=float)
    if coordinates.shape != (len(masses), 3) or np.any(masses <= 0.0):
        raise ValueError("coordinates and positive masses differ in size")
    dimension = 3 * len(masses)
    if modes.ndim == 3:
        if modes.shape[1:] != coordinates.shape:
            raise ValueError("normal modes and coordinates differ in size")
        modes = modes.reshape((len(modes), dimension))
    if modes.ndim != 2 or modes.shape[1] != dimension:
        raise ValueError("mass-weighted modes must have shape (nmodes, 3*natoms)")
    indices = (
        np.arange(len(modes), dtype=int)
        if mode_indices is None
        else np.asarray(tuple(mode_indices), dtype=int).reshape(-1)
    )
    if np.any(indices < 0) or np.any(indices >= len(modes)) or len(np.unique(indices)) != len(indices):
        raise ValueError("mode indices must be unique and in range")
    raw_steps = np.asarray(steps_mass_weighted_bohr_sqrt_amu, dtype=float)
    steps = (
        np.full(len(indices), float(raw_steps), dtype=float)
        if raw_steps.ndim == 0
        else raw_steps.reshape(-1)
    )
    if len(steps) != len(indices) or np.any(~np.isfinite(steps)) or np.any(steps <= 0.0):
        raise ValueError("one positive finite displacement step is required per mode")

    inverse_sqrt_mass = 1.0 / np.sqrt(np.repeat(masses, 3))
    directions = modes[indices] * inverse_sqrt_mass[None, :]
    reference = _validated_cartesian_hessian(
        hessian_evaluator(coordinates.copy()), dimension
    )
    first = np.empty((len(indices), dimension, dimension), dtype=float)
    second = np.empty_like(first)
    flat = coordinates.reshape(-1)
    for row, (direction, step) in enumerate(
        zip(directions, steps, strict=True)
    ):
        plus_coordinates = (flat + step * direction).reshape(coordinates.shape)
        minus_coordinates = (flat - step * direction).reshape(coordinates.shape)
        plus = _validated_cartesian_hessian(
            hessian_evaluator(plus_coordinates), dimension
        )
        minus = _validated_cartesian_hessian(
            hessian_evaluator(minus_coordinates), dimension
        )
        first[row] = (plus - minus) / (2.0 * step)
        second[row] = (plus - 2.0 * reference + minus) / (step * step)
    return ModeDisplacedHessianSet(
        mode_indices=indices,
        steps_mass_weighted_bohr_sqrt_amu=steps,
        cartesian_directions_per_sqrt_amu=directions,
        reference_hessian_hartree_per_bohr2=reference,
        first_derivatives=first,
        second_derivatives=second,
        model=model,
    )


def qm_ir_reference_from_engine(
    engine: str,
    path: Path | str,
    *,
    cluster_id: int | str,
    representative_frame_index: int,
    environment: PointChargeEnvironment,
    dipole_jacobian_au_per_bohr: np.ndarray | None = None,
    **backend_paths,
) -> ClusterIRReference:
    """Load a cluster reference through MATRIX's common QM backend dispatch.

    Hessians from Gaussian/GDV, ORCA, Molpro, MRCC, CFOUR, xTB, PySCF and the
    enriched MATRIX XYZ format are accepted.  Gaussian FCHK additionally
    supplies its analytic Cartesian dipole derivatives and total energy.
    Other backends can pass a common Cartesian dipole Jacobian explicitly until
    their native property parser exposes it.
    """

    source_path = Path(path)
    data = _cached_hessian_input(
        str(engine),
        source_path,
        source_path.stat().st_mtime_ns if source_path.is_file() else -1,
        tuple(sorted((str(key), str(value)) for key, value in backend_paths.items())),
    )
    energy = None
    dipole = dipole_jacobian_au_per_bohr
    normalized = str(engine).strip().lower().replace("_", "-")
    if normalized in {"gaussian", "g16", "gdv", "gaussian-fchk"} and source_path.suffix.lower() in {
        ".fchk",
        ".fch",
    }:
        from matrix_gaussian import read_gaussian_fchk

        native = read_gaussian_fchk(source_path)
        energy = native.total_energy_hartree
        if dipole is None and native.dipole_derivatives_au_per_bohr.size:
            dimension = 3 * len(native.atomic_numbers)
            if native.dipole_derivatives_au_per_bohr.size == 3 * dimension:
                dipole = np.asarray(
                    native.dipole_derivatives_au_per_bohr, dtype=float
                ).reshape(dimension, 3).T
    return ClusterIRReference(
        cluster_id=cluster_id,
        representative_frame_index=representative_frame_index,
        atomic_numbers=data.atomic_numbers,
        coordinates_bohr=data.cartesian_coordinates_bohr,
        masses_amu=data.masses_amu,
        cartesian_hessian_hartree_per_bohr2=data.cartesian_hessian,
        environment=environment,
        energy_hartree=energy,
        dipole_jacobian_au_per_bohr=dipole,
        source=data.source,
        provenance={
            **dict(data.provenance),
            "CYTHER_REFERENCE": "cluster-medoid",
            "QM_BACKEND": str(engine),
        },
    )


@lru_cache(maxsize=64)
def _cached_hessian_input(
    engine: str,
    source_path: Path,
    source_mtime_ns: int,
    backend_paths: tuple[tuple[str, str], ...],
):
    from matrix_qm import hessian_input_from_engine

    return hessian_input_from_engine(
        engine,
        source_path,
        **dict(backend_paths),
    )


def analyze_cluster_ir_frame(
    reference: ClusterIRReference,
    frame_environment: PointChargeEnvironment,
    interaction_model: AnalyticInteractionModel,
    *,
    frame_index: int,
    project_external: bool = True,
    metric_coordinates_bohr: np.ndarray | None = None,
) -> ClusterIRFrameResult:
    """Apply the differential Hessian vertically at the medoid geometry.

    No member-specific geometry optimization or displacement is performed.
    The solute geometry is exactly ``reference.coordinates_bohr`` for both
    interaction evaluations, so the result isolates solvent-field fluctuations
    inside a structurally compact cluster.
    """

    from matrix_gf import cartesian_normal_modes_from_hessian

    coordinates = reference.coordinates_bohr
    current = interaction_model.evaluate(coordinates, frame_environment, derivative_order=2)
    baseline = interaction_model.evaluate(coordinates, reference.environment, derivative_order=2)
    delta_energy = current.energy_hartree - baseline.energy_hartree
    delta_gradient = (
        current.gradient_hartree_per_bohr - baseline.gradient_hartree_per_bohr
    )
    delta_hessian = (
        current.hessian_hartree_per_bohr2 - baseline.hessian_hartree_per_bohr2
    )
    hessian = reference.cartesian_hessian_hartree_per_bohr2 + delta_hessian
    hessian = 0.5 * (hessian + hessian.T)
    metric_coordinates = (
        coordinates
        if metric_coordinates_bohr is None
        else np.asarray(metric_coordinates_bohr, dtype=float)
    )
    if metric_coordinates.shape != coordinates.shape:
        raise ValueError("metric geometry and reference geometry differ in size")
    modes = cartesian_normal_modes_from_hessian(
        hessian,
        reference.masses_amu,
        metric_coordinates,
        project_external=project_external,
        source=(
            f"CYTHER cluster={reference.cluster_id} frame={frame_index} "
            f"reference={reference.representative_frame_index}"
        ),
    )
    dipole_jacobian = _differential_dipole_jacobian(reference, current, baseline)
    dipole_derivatives = None
    strengths = None
    if dipole_jacobian is not None:
        inverse_sqrt_mass = 1.0 / np.sqrt(np.repeat(reference.masses_amu, 3))
        physical_modes = modes.mass_weighted_modes.reshape(
            len(modes.frequencies_cm), -1
        ) * inverse_sqrt_mass[None, :]
        dipole_derivatives = dipole_jacobian @ physical_modes.T
        strengths = np.einsum("im,im->m", dipole_derivatives, dipole_derivatives)
    return ClusterIRFrameResult(
        cluster_id=reference.cluster_id,
        frame_index=int(frame_index),
        reference_frame_index=reference.representative_frame_index,
        delta_interaction_energy_hartree=float(delta_energy),
        energy_hartree=(
            None
            if reference.energy_hartree is None
            else float(reference.energy_hartree + delta_energy)
        ),
        delta_gradient_hartree_per_bohr=delta_gradient,
        cartesian_hessian_hartree_per_bohr2=hessian,
        frequencies_cm=modes.frequencies_cm,
        mass_weighted_modes=modes.mass_weighted_modes,
        dipole_derivatives_au=dipole_derivatives,
        ir_strengths_au2=strengths,
        interaction_model=interaction_model.name,
    )


def analyze_cluster_ir_frames(
    reference: ClusterIRReference,
    frame_environments: Sequence[PointChargeEnvironment],
    interaction_model: AnalyticInteractionModel,
    *,
    frame_indices: Sequence[int] | None = None,
    workers: int = 1,
    project_external: bool = True,
    metric_coordinates_bohr: np.ndarray | None = None,
) -> tuple[ClusterIRFrameResult, ...]:
    """Analyze independent cluster members in deterministic parallel order."""

    environments = tuple(frame_environments)
    indices = (
        tuple(range(len(environments)))
        if frame_indices is None
        else tuple(int(value) for value in frame_indices)
    )
    if len(indices) != len(environments):
        raise ValueError("frame_indices and frame_environments differ in length")
    if int(workers) < 1:
        raise ValueError("workers must be positive")

    def evaluate(item: tuple[int, PointChargeEnvironment]) -> ClusterIRFrameResult:
        index, environment = item
        return analyze_cluster_ir_frame(
            reference,
            environment,
            interaction_model,
            frame_index=index,
            project_external=project_external,
            metric_coordinates_bohr=metric_coordinates_bohr,
        )

    items = tuple(zip(indices, environments, strict=True))
    if int(workers) == 1:
        return tuple(evaluate(item) for item in items)
    with ThreadPoolExecutor(max_workers=int(workers)) as executor:
        return tuple(executor.map(evaluate, items))


def _differential_dipole_jacobian(
    reference: ClusterIRReference,
    current: InteractionJet,
    baseline: InteractionJet,
) -> np.ndarray | None:
    result = (
        None
        if reference.dipole_jacobian_au_per_bohr is None
        else reference.dipole_jacobian_au_per_bohr.copy()
    )
    current_jacobian = current.dipole_jacobian_au_per_bohr
    baseline_jacobian = baseline.dipole_jacobian_au_per_bohr
    if (current_jacobian is None) != (baseline_jacobian is None):
        raise ValueError("interaction model returned inconsistent dipole response")
    if current_jacobian is not None:
        correction = current_jacobian - baseline_jacobian
        result = correction if result is None else result + correction
    return result


def _validated_cartesian_hessian(values: np.ndarray, dimension: int) -> np.ndarray:
    hessian = np.asarray(values, dtype=float)
    if hessian.shape != (dimension, dimension):
        raise ValueError("analytic Hessian evaluator returned an invalid shape")
    if np.any(~np.isfinite(hessian)):
        raise ValueError("analytic Hessian evaluator returned non-finite values")
    if not np.allclose(hessian, hessian.T, rtol=1.0e-8, atol=1.0e-10):
        raise ValueError("analytic Hessian evaluator returned a nonsymmetric matrix")
    return 0.5 * (hessian + hessian.T)


__all__ = [
    "AnalyticInteractionModel",
    "ClusterIRFrameResult",
    "ClusterIRReference",
    "FixedChargeElectrostaticModel",
    "GaussianChargeElectrostaticModel",
    "InteractionJet",
    "ModeDisplacedHessianSet",
    "PointChargeEnvironment",
    "analyze_cluster_ir_frame",
    "analyze_cluster_ir_frames",
    "assemble_multilevel_harmonic_hessian",
    "qm_ir_reference_from_engine",
    "zaff_hessian_differences_along_modes",
]
